import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug573_575 as m


def test_permutations():
    r = np.vstack([np.ones(22),np.arange(1.,23.),np.arange(22.,0.,-1)])
    j = np.zeros_like(r)
    j[1,-1] = r[1,-1]
    j[2,0] = r[2,0]
    np.testing.assert_array_equal(m.paths(r,j),[[0,1,0],[1,1,1],[0,1,0]])
    r[1,[17,21]] = r[1,[21,17]]
    assert not m.paths(r,r)[1,1]
    assert not m.paths(r,r)[:,2].any()


def test_votes():
    r = np.ones((2,22))
    r[0,-5:] = 2.
    r[1,-6:] = 2.
    np.testing.assert_array_equal(m.paths(r,0*r)[:,0],[False,True])
    with pytest.raises(ValueError):
        m.paths(r,r*2)


def data():
    x = pd.DataFrame(dict(ticker='x',date=pd.date_range('2015-01-01',periods=60),
                          rv=np.arange(60.)+1.,broken=False))
    return x.assign(B=x.rv.shift().rolling(22).mean(),jump=x.rv*.05)


def test_cut_and_replace():
    x = data()
    expected = m.lag(x,x).iloc[:47]
    p = x.iloc[:47]
    pd.testing.assert_frame_equal(m.lag(p,p),expected)
    x.loc[46:,'rv'] *= 17.
    x.loc[46:,'jump'] = 0.
    x.B = x.rv.shift().rolling(22).mean()
    pd.testing.assert_frame_equal(m.lag(x,x).iloc[:47],expected)
    x.loc[21,'broken'] = True
    with pytest.raises(ValueError,match='broken'):
        m.lag(x,x)


def test_scale():
    x = data()
    x = x.join(m.lag(x,x)).dropna()
    x['y'] = x.rv*1.1
    x.loc[x.index[0],'y'] = 0.
    for factor in (1.,100.):
        g = x.assign(B=x.B*factor,y=x.y*factor)
        fits = m.profile(g,5,None,None,1.)
        s = 1.,0.,{},fits
        v = np.stack([m.forecast(g,s,5,t)[0] for t in 'PVT'])
        assert (v>0).all()
        if factor==1.:
            expected = v
        else:
            np.testing.assert_allclose(v/factor,expected)
        assert v[0,0]==v[0,1] and v[2,0]!=v[2,1]


def test_empty():
    a = np.zeros(22,int)
    child,parent = m.cells(np.zeros(22),a,a,2.)
    np.testing.assert_array_equal(parent,[.5,.5,1.,1.])
    np.testing.assert_array_equal(child,[.25,.5,1.,1.])


def test_target_maturity():
    frame = data().assign(h=22)
    frame['tp'] = frame.date.shift(-22)
    frame['drop_train'] = False
    cut = frame.date.iloc[42]
    mature = m.runner.mem.mature
    expected = mature((None,frame),cut)
    assert len(expected)==20
    frame['y'] = frame.rv.shift(-22)
    expected = mature((None,frame),cut)
    frame.loc[frame.tp>=cut,'y'] = 1.e20
    pd.testing.assert_frame_equal(mature((None,frame),cut),expected)
    pd.testing.assert_frame_equal(mature((None,frame.iloc[:20]),cut),expected)
    frame.loc[0,'tp'] = frame.date.iloc[0]
    with pytest.raises(ValueError,match='calendar'):
        mature((None,frame),cut)
