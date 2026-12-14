import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug291_293 import inputs


def test_before():
    day = pd.Timestamp('2019-01-05')
    q = pd.DataFrame([(i,t,np.exp(1.+(i==0))) for i in range(17)
                      for t in pd.date_range('2019-01-03',periods=10)],
                     columns=['ticker','tp','rv']).assign(H152_P22=1.,state=2)
    q['date'] = q.tp-pd.Timedelta('1d')
    e = pd.DataFrame(dict(ticker=[0],known=day,kind=279))
    p = pd.DataFrame(dict(ticker=0,date=day+pd.to_timedelta([-1,0,3,8,22],unit='D')))
    for n in (291,292,293):
        x = inputs(p,q,e,n)
        np.testing.assert_allclose(x,np.vstack([np.zeros(3),np.eye(3),np.zeros(3)]))
        z = q.copy()
        z.loc[z.tp>=day,['rv','state']] = [1.,0]
        np.testing.assert_array_equal(x,inputs(p,z,e,n))
