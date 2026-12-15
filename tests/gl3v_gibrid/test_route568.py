"""Path calibration tests, generated data only."""
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import route568 as r, reentry568 as m


def panel():
    x = pd.DataFrame(dict(ticker=np.repeat(['A','IRAO','B','C'],100),
                     date=np.tile(pd.date_range('2015-01-01',periods=100),4)))
    rng = np.random.default_rng(568)
    return x.assign(rv=1.,jump=rng.integers(0,2,size=len(x)).astype(float))


@pytest.mark.parametrize('bits,j,c', [([0,1,1,0,0,1],1,1),([1,1,1,1,1,0],6,2),
                                      ([1]*6,7,0),([0]*6,1,2),([1,0,1,0,1,1],2,1)])
def test_exit(bits,j,c):
    x = panel()
    x.loc[4:9,'jump'] = bits
    a = r.labels(x)
    row = a[(a.ticker=='A')&(a.date==x.date.iloc[4])&(a.h==5)].iloc[0]
    assert (row.exit_step,row.route,row.tp)==(j,c,x.date.iloc[9])
    locked = a[(a.ticker=='IRAO')&(a.date<=r.BREAK)&(a.tp>=r.BREAK)]
    assert len(locked) and locked.route.eq(-1).all()


def test_states():
    x = panel()
    x.loc[[0,1],'jump'] = [0.,1.]
    x.loc[[100,101,200,201,300,301],'jump'] = 1.
    assert r.states(x).iloc[2]==0
    x.loc[100,'jump'] = 0.
    assert r.states(x).iloc[2]==1
    x = x.drop(index=[100,200])
    assert r.states(x).iloc[2]==-1


def test_future():
    x = panel()
    cut = x.date.iloc[66]
    def prior(raw):
        a = r.labels(raw)
        g = a.merge(raw[r.KEY].assign(state=r.states(raw)),on=r.KEY)
        v = m.mem.mature((None,g.assign(B=1.,y=1.,jump=0.,drop_train=False),None),cut)
        return v.sort_values(['ticker','h','date']).reset_index(drop=True)
    ref = prior(x)
    prev = r.states(x).loc[x.date<=cut]
    x.loc[x.date>=cut,'jump']=0.
    for raw in [x,x.loc[x.date<=cut]]:
        pd.testing.assert_series_equal(prev,r.states(raw).loc[raw.date<=cut])
        pd.testing.assert_frame_equal(ref,prior(raw),check_exact=True)
    with pytest.raises(ValueError):
        r.states(pd.concat([x,x]))


def test_constant_scale():
    g = pd.DataFrame(dict(route=[1,2,2,1]*19,exit_step=[1,2,1,1]*19,
                          ratio=1.,state=[0,1,2,3]*19))
    own = r.moments(g,2)
    prob = r.formulas(own,tuple(0*x for x in own))
    for k,item in prob.items():
        np.testing.assert_allclose(item[:,6:],1.,atol=1.e-14)
        assert np.all(item[:,0]>0.)
        if k==22:
            np.testing.assert_array_equal(item[:,:3],item[:,3:6])
    assert r.smooth(0.,0.,.75)==.75


def test_donors():
    x = panel()
    g = r.labels(x).query('h==5 and route>=0').assign(B=1.,y=2.,jump=0.,state=2)
    t = r.panel(g.groupby('ticker'),5)
    own = r.moments(r.history(g[g.ticker=='A'])[2],6)
    rest = r.moments(pd.concat([r.history(block)[2] for key,block in g.groupby('ticker')
                                if key!='A']),6)
    expected = r.formulas(own,rest)
    for k in m.K:
        np.testing.assert_allclose(t['A'][-1][k],expected[k],atol=1.e-14)
    assert r.panel([('A',g.iloc[:21])],5)['A'][1] is None
