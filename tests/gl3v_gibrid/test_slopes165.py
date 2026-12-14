import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug165_167 import slopes


def test_separate_slopes():
    p = pd.DataFrame([(i,t) for i in range(3) for t in pd.date_range('2018-01-01',periods=10)],
                     columns=['ticker','date']).sample(frac=1,random_state=8).reset_index(drop=True)
    p = p.assign(tp=p.date+pd.Timedelta(days=2),rv=.5+p.ticker,H152_P22=1.)
    x = np.column_stack((p.date.dt.day/10,p.ticker/2,p.date.dt.day>=7))
    for k,b in slopes(p,x):
        for i,row in p.iterrows():
            def estimate(mask,u,prior):
                z = x[mask]
                return np.linalg.solve(z.T@z+u*np.eye(3),z.T@(p.rv[mask].to_numpy()-1)+u*prior)
            use = p.tp<row.date
            expected = estimate(use&(p.ticker==row.ticker),k,estimate(use,17,0.))
            np.testing.assert_allclose(b[i],expected,atol=1.e-15)
