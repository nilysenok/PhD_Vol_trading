import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug426_428 import paired,levels,innovation,inputs


def fixture():
    t = pd.date_range('2016-01-01',periods=5)
    b = pd.DataFrame({'ticker':np.repeat(list('ABCDEFGHIJKLMNOPQ'),5),
                      'tp':np.tile(t,17),'rv':2.,'H152_P22':1.})
    return (b.assign(date=b.tp-pd.Timedelta(days=5)),
            b.assign(date=b.tp-pd.Timedelta(days=1),H152_P22=1.5))


def test_innovation():
    r = np.array([1.,-1.,1.])
    s = np.array([1.,0.,1.])
    np.testing.assert_allclose(innovation(r,s),[1.,0.,1/3],atol=1e-15)


def test_invalid_pairs():
    a,b = fixture()
    with pytest.raises(ValueError):
        paired(b,a)
    with pytest.raises(AssertionError):
        paired(a,b.assign(rv=1.))
    with pytest.raises(pd.errors.MergeError):
        paired(pd.concat([a,a]),b)


@pytest.mark.parametrize('n',[426,427,428])
def test_future(n):
    a,b = fixture()
    p = b.assign(date=b.tp)
    x = levels(paired(a,b),22,n)
    for t in p.date.unique():
        y = levels(paired(a,b[b.tp<=t]),22,n)
        query = p[p.date<=t]
        ref = inputs(query,x)[1]
        np.testing.assert_array_equal(ref,inputs(query,y)[1])
        changed = b.copy()
        changed.loc[changed.tp>=t,'H152_P22'] = 300.
        z = levels(paired(a,changed),22,n)
        np.testing.assert_array_equal(ref,inputs(query,z)[1])
    y = levels(paired(a,b.drop(index=2)),22,n)
    assert y.A.iloc[1]==y.A.iloc[2]
    assert (inputs(p[p.date==p.date.min()],x)[1]==0).all()
