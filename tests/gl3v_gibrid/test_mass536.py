import pandas as pd
import numpy as np
from scipy.special import logit
from models_v2.gl3v.gibrid import mass536 as m


def test_balance_and_unique_logit_shift():
    gen = np.random.default_rng(539)
    a = gen.uniform(.1,.99,17)
    l,b = gen.uniform(.01,.5,(2,11,17))
    p = m.balanced(a,l,b)
    np.testing.assert_allclose(p@a,b@a,atol=1.e-13)
    np.testing.assert_allclose(np.ptp(logit(p)-logit(l),axis=1),0.,atol=1.e-13)
    np.testing.assert_allclose(m.balanced(a,l,l),l)
    np.testing.assert_allclose(m.balanced(a[::-1],l[:,::-1],b[:,::-1]),p[:,::-1])
    np.testing.assert_allclose(m.balanced(a,l*0+.02,l*0+.8),.8)


def test_lag_and_same_day_only():
    days = pd.date_range('2018-01-01',periods=8,name='date')
    j = pd.DataFrame(0,index=days,columns=pd.Index(range(17),name='ticker'))
    j.iloc[0,1] = 1
    j.iloc[1,2:4] = 1
    j.iloc[2,2] = 2
    assert m.targets(j).sync.sum()==2
    vals = m.before(j,days[:4])
    np.testing.assert_array_equal(m.breadth(vals),[0,2,3,1])
    j.iloc[3:] = 1
    np.testing.assert_array_equal(m.before(j,days[:4]),vals)
    np.testing.assert_array_equal(m.before(j.iloc[:3],days[:4]),vals)


def test_fixed_universe_and_hidden_labels():
    rng = np.random.default_rng(539)
    q = pd.DataFrame(rng.integers(0,3,size=(17,17)),columns=m.CODES)
    q = q.assign(ticker=np.arange(17),speed=.1,B=.05,transport=.5,J=1,sync=True)
    model = {}
    for i in range(17):
        j,s,l = rng.integers(0,3,size=(3,60))
        model[22,i] = (1.,),m.params(rng.uniform(.25,2,60),j,(j==1)&(l==1),s,l)
    full = m.adjust(q,22,model)[0]
    sub = q.iloc[[9,1,7]].assign(J=0,sync=False)
    pd.testing.assert_frame_equal(m.adjust(sub,22,model)[0],full.loc[sub.index])
    assert np.isfinite(full).all(axis=None)


def test_no_events_or_history():
    empty = np.array([],int)
    par = m.params(empty,empty,empty.astype(bool),empty,empty)
    np.testing.assert_allclose(par['size'],1.)
    np.testing.assert_allclose(par['b'],.5)
    np.testing.assert_allclose(par['mu'],1.)
