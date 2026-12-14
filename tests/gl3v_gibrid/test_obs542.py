from itertools import product
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import obs542 as m


def test_random_position():
    for n in range(1,9):
        u = np.array(list(product([False,True],repeat=n)))
        a = np.ones((len(u),n+1),bool)
        p = np.tile(np.linspace(0,1,n),(len(u),1))
        v = m.paired(a,u,p)
        for k in range(n+1):
            np.testing.assert_allclose(v[u.sum(1)==k,2:].mean(0),0.,atol=1.e-15)


def test_no_bridge():
    a = np.array([[True,True,False,True,True],[True,False,True,False,True]])
    u = np.array([[True,False,False,False],[True,True,True,True]])
    v = m.paired(a,u,np.array([[.25,1.,1.,.75],[.5,.5,.5,.5]]))
    np.testing.assert_allclose(v[0],[.5,.5,.25,.125])
    assert np.isnan(v[1]).all()


def test_held_back_and_broken():
    has = np.ones((28,51),bool)
    good = np.ones(28,bool)
    has[1:4] = False
    good[2] = False
    out = m.norm(has,good)
    np.testing.assert_allclose(out[[0,1,2,3,4,26],0],[.5,1/3,2/4,2/4,3/5,1/24])


def test_exclusion_and_truncate():
    x = pd.MultiIndex.from_product([range(17),range(28)],names=m.KEY).to_frame(index=False)
    x['broken'] = False
    grid = np.random.default_rng(540).integers(1,5,size=(len(x),51)).astype(float)
    grid[0] = np.nan
    got = m.signals(x,grid)
    assert got.width[0]==1 and got.unexpected[0]==.5
    assert got.rate[0]==0
    grid[0] = 4
    next_ = m.signals(x,grid)
    assert next_.others[0]==got.others[0] and next_.width[0]==0
    keep = x.date.lt(17)
    m1 = m.signals(x[keep],grid[keep])
    grid[~keep] = np.nan
    pd.testing.assert_frame_equal(next_[keep],m1)
    pd.testing.assert_frame_equal(m.signals(x,grid)[keep],m1)
    x.loc[(x.ticker>=12)&x.date.eq(0),'broken'] = True
    assert m.signals(x,grid).loc[0].isna().all()


def test_exact_slot():
    bars = pd.DataFrame(dict(timestamp=pd.to_datetime(['2014-12-01 10:00','2014-12-01 18:20']),
        volume=[0.,1.],open=[1.,1.],close=[1.,1.],high=[1.,1.],low=[1.,1.]))
    assert np.isfinite(m.slots(bars,pd.to_datetime(['2014-12-01']))).sum()==1
