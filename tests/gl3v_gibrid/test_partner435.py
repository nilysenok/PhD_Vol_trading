import numpy as np
import pytest
import pandas as pd
from models_v2.gl3v.gibrid.krug435_437 import pairs,evaluate


def test_pairs():
    z = np.ones((3,17))
    z[0,:2] = [7.,3.]
    z[1,2] = 100.
    z[2,:8] = 5.
    d,p,g = pairs(z)
    assert d[0,0]==d[0,1]==2./16 and p[0,0]==1./16
    assert (d<=z-1).all() and (d[p==0]==0).all()
    assert g[2,0]==1 and g[2,16]==2
    for v,w in zip((d,p,g),pairs(z[:,::-1])):
        np.testing.assert_array_equal(v,w[:,::-1])


@pytest.mark.parametrize('n',[435,436,437])
def test_time(n):
    p = pd.DataFrame({'ticker':np.tile(np.arange(17),7),
                      'date':np.repeat(pd.date_range('2018-01-01',periods=7),17)})
    rv = np.where(p.ticker<p.date.dt.day+4,4.,1.)
    p = p.assign(rv=rv,tp=p.date+pd.Timedelta(days=1),H152_P22=1.,
                 C=1.,D=0.,M=1.,L=1.,w=.5,f_harj=1.).drop(index=18).reset_index(drop=True)
    t = p.date.max()-pd.Timedelta(days=1)
    a = evaluate(p,n)
    p.loc[p.tp>=t,'rv'] = 1.e6
    b = evaluate(p,n)
    for k in a:
        cols = ['G','source_date','x1','x2','x3','B',f'H{n}_{k}']
        pd.testing.assert_frame_equal(a[k].loc[p.date<=t,cols],b[k].loc[p.date<=t,cols],check_exact=True)
        assert a[k].B.iloc[0]==0 and a[k].G.iloc[0]==4
        assert a[k].source_date.iloc[50]==p.tp.iloc[0]
