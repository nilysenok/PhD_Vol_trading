import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug159_161 import features,ridge


@pytest.mark.parametrize('n',[159,160,161])
def test_prefix(n):
    p = pd.DataFrame([(i,t) for i in range(17) for t in pd.date_range('2018-01-01',periods=10)],
                     columns=['ticker','date']).sample(frac=1,random_state=8)
    p = p.assign(tp=p.date+pd.Timedelta(days=1),rv=.5+p.ticker*.1+p.date.dt.day/100,H152_P22=1.)
    p = p[~((p.ticker==7)&(p.date.dt.day==4))]
    x = features(p,p,n)
    if n==160:
        np.testing.assert_allclose(x.sum(1),0,atol=1.e-14)
    else:
        assert (x[np.arange(len(p)),p.ticker]==0).all()
    if n==161:
        assert x.min()>=0
    b = ridge(p,x)
    for t in p.date.unique():
        a = p.date==t
        np.testing.assert_allclose(features(p[a],p[p.tp<t],n),x[a])
    for i in range(len(p)):
        u = (p.tp<p.date.iloc[i])&(p.ticker==p.ticker.iloc[i])
        z = x[u]
        coef = np.linalg.solve(z.T@z+5*np.eye(17),z.T@(p.rv[u].to_numpy()-1))
        assert b[5][i]==pytest.approx(np.clip(x[i]@coef,-np.log(2),np.log(2)))
