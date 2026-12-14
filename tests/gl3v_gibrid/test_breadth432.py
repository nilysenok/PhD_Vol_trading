import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug432_434 import state,evaluate


def sample():
    p = pd.DataFrame({'ticker':np.tile(np.arange(17),7),
                      'date':np.repeat(pd.date_range('2018-01-01',periods=7),17)})
    rv = np.where(p.ticker<p.date.dt.day+4,4.,1.)
    return p.assign(rv=rv,tp=p.date+pd.Timedelta(days=1),H152_P22=1.,
                    C=1.,D=0.,M=1.,L=1.,w=.5,f_harj=1.)


def test_cutoffs():
    q,z,j,ok = state(sample())
    assert j[:17].sum()==0 and j[17:34].sum()==18
    assert (q.G[:34]==8).all() and q.G.iloc[34]==5 and q.G.iloc[51]==7
    p = sample().drop(index=33).reset_index(drop=True)
    q,z,j,ok = state(p)
    assert j[17:33].sum()==0 and not ok[17:33].any()
    assert q.G.iloc[50]==5


@pytest.mark.parametrize('n',[432,433,434])
def test_time(n):
    p = sample()
    t = p.date.max()-pd.Timedelta(days=1)
    a = evaluate(p,n)
    p.loc[p.tp>=t,'rv'] = 1.e6
    b = evaluate(p,n)
    for k in a:
        cols = ['G','source_date','x1','x2','x3','B',f'H{n}_{k}']
        pd.testing.assert_frame_equal(a[k].loc[p.date<=t,cols],b[k].loc[p.date<=t,cols],check_exact=True)
        for i in range(n-430,4):
            assert (a[k][f'x{i}']==0).all()
