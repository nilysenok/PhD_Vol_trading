import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug480_482 import design,fit,apply


@pytest.mark.parametrize('n',[480,481,482])
def test_gradient(n):
    dates = pd.date_range('2014-01-01',periods=5)
    p = pd.DataFrame(dict(date=dates,tp=dates+pd.Timedelta(days=1),ticker='A',
                          w=.25,L=2.,M=1.5,C=.9,D=1.,f_harj=1.,rv=[2,30,1,1,1]))
    p['H152_P22'] = apply(p,0.)
    x,q = design(p)
    def loss(a):
        y = p.rv/apply(p,a*x[:,0])
        return y-np.log(y)-1
    np.testing.assert_allclose((loss(1.e-5)-loss(-1.e-5))/2.e-5,
                               x[:,0]*q*(1-p.rv/p.H152_P22),rtol=1.e-8)
    d = fit(p,x,q,n)['P22']
    assert (d.B.iloc[:2]==0).all() and (d[f'H{n}_P22']>p.C*p.D).all()
    p.loc[1:,'rv'] = 1.e6
    np.testing.assert_array_equal(d.B.iloc[:3],fit(p,x,q,n)['P22'].B.iloc[:3])
