import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug483_485 import split,design,regress
from models_v2.gl3v.gibrid.krug273_275 import apply


def test_opposite():
    r = np.array([0.,-2.,1.,-1.,2.])
    s = np.array([1.,1.,-2.,-1.,-2.])
    x = split(r,s)
    np.testing.assert_array_equal(x[:,2],[0,.5,.5,0,2/3])
    np.testing.assert_array_equal(x,split(-r,-s)[:,[1,0,2]])
    np.testing.assert_allclose(x[:,0]/(1-x[:,0])-x[:,1]/(1-x[:,1]),r)


@pytest.mark.parametrize('n',[483,484,485])
def test_future(n):
    dates = pd.date_range('2014-01-01',periods=5)
    p = pd.DataFrame(dict(date=dates,tp=dates+pd.Timedelta(days=1),ticker='A',
                          w=.25,L=2.,M=1.5,C=.9,D=1.,f_harj=1.,rv=[2,30,1,1,1]))
    p['H152_P22'] = apply(p,0.)
    d = regress(p,design(p,n),n)['P22']
    assert (d.B.iloc[:2]==0).all() and (d[f'H{n}_P22']>p.C*p.D).all()
    p.loc[1:,'rv'] = 1.e6
    np.testing.assert_array_equal(d.B.iloc[:3],regress(p,design(p,n),n)['P22'].B.iloc[:3])
