import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug444_446 import pairs,project


def make():
    d = pd.DataFrame(np.random.default_rng(42).normal(size=(100,5)),
                     columns=list('UCBYA'),index=pd.date_range('2014-01-01',periods=100))
    d['Y'] = d.U.shift(fill_value=0)
    return d


def test_direction():
    d = make()
    f,r,c = [pairs(d,n) for n in (444,445,446)]
    np.testing.assert_array_equal(f.Y,f.U)
    np.testing.assert_array_equal(f.Ax,r.Ay)
    np.testing.assert_array_equal(f.Ay,r.Ax)
    np.testing.assert_array_equal(f.Ay,c.Ax)
    np.testing.assert_array_equal(c.Ay,c.Ax)
    assert not (r.Y==r.U).all()
    pd.testing.assert_index_equal(f.index,r.index)


@pytest.mark.parametrize('n',[444,445,446])
def test_gap(n):
    d = make()
    d = d.drop(d.index[20:27])
    z = pairs(d,n)
    assert d.index[20] not in z.index
    assert len(z)==len(d)-2
    np.testing.assert_array_equal(project(z.to_numpy(),443)[:10],
                                  project(pairs(d.iloc[:75],n).to_numpy(),443))
