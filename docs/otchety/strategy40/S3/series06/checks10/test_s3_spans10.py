from spans import describe,compare
import numpy as np


def example():
    m = np.r_[np.full(144,539),np.repeat(np.arange(540,624),21),623]
    z = np.zeros((len(m)*9,17),np.int8)
    f = z.copy()
    t = 145*9
    f[t+2,1],f[t+6,1],f[t+11,1],f[t+14,1] = 1,-1,1,-1
    order = z.copy()
    order[t,1],order[t+9,1] = 1,1
    k = z.astype(bool)
    k[t:t+20,1] = True
    p = np.ones((len(m),17))
    return dict(state=k,months=m,main_fills=f,main_orders=order,main_held=f.cumsum(0),
                main_P=p,main_G=p*.001,main_C=p*.0001,
                trades=np.array([[1,t+2,t+6,2.,0],[1,t+11,t+14,-1.,0]]))


def test_two_fills():
    x = example()
    p,q = describe(x)
    assert q['episodes']==1 and q['tickets']==2 and q['closed']==2
    assert q['episode_hours'][1]==20 and q['held_hours'][1]==7 and q['trade_hours'][1]==3.5
    assert q['short']==1 and q['short_pp']==1 and q['long']==0
    z = compare(x,x,p,p)
    assert z['common']==1 and z['same_buy']==2 and z['held_overlap']==1
    assert z['h2']['equal']==0 and z['distance']==0


def test_new_k():
    x = example()
    x['state'][145*9+7,1]=False
    _,q = describe(x)
    assert q['episodes']==2 and q['h1']['quarters']==1


def test_k0_only():
    import pytest
    x = example()
    t = 165*9
    x['state'][t-1:t+6,3] = True
    x['rights'] = np.zeros_like(x['state'])
    x['rights'][t:,3] = True
    x['main_fills'][t,3],x['main_fills'][t+4,3] = 1,-1
    x['main_held'] = x['main_fills'].cumsum(0)
    x['trades'] = np.vstack((x['trades'],[3,t,t+4,0.,0]))
    with pytest.raises(AssertionError):
        describe(x)
    _,q = describe(x,True)
    assert q['monthly']==1 and q['episodes']==2
    x['rights'][t-1,3] = True
    with pytest.raises(AssertionError):
        describe(x,True)
