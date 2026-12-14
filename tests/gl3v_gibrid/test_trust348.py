import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug348_350 import trust


def test_no_same_date_or_future_residual():
    d = pd.date_range('2018-03-01',periods=10)
    p = pd.DataFrame(dict(ticker=['A','B']*5,date=d,tp=d+pd.Timedelta(days=2),
                          rv=[.5,2]*5,H152_P22=1.))
    u = np.full(len(p),.2)
    a = trust(p,u)
    for i,t in enumerate(d):
        b = trust(p.assign(rv=p.rv.where(p.tp<t,99)),u)
        for k in a:
            assert a[k][i]==b[k][i] and 0<=b[k][i]<=1
    assert a['P22'][2]==1 and a['P22'][3]<1
    assert a['P63'][4]<a['P22'][4] and np.all(a['P5']==1)
