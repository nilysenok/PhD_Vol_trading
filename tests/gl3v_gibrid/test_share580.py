import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import share580 as m


def test_scale_share_and_interaction():
    rng = np.random.default_rng(580)
    u,g,y = np.exp(rng.normal(size=(3,39,17)))
    s = m.split(u,g)
    market,share,other = np.moveaxis(s,2,0)
    np.testing.assert_allclose(market*share/u,g)
    np.testing.assert_allclose(other[:,4],u[:,4]*np.delete(g,4,1).sum(1)/np.delete(u,4,1).sum(1))
    _,error = m.interaction(y,u,g,market,share)
    assert np.max(error)<1.e-12
    np.testing.assert_allclose(m.split(u[:,::-1],g[:,::-1]),s[:,::-1])
    g[:,4] *= 1.e20
    np.testing.assert_allclose(m.split(u,g)[:,4,2],other[:,4])


def test_constant_extreme_and_balanced():
    u = np.ones((1,17))
    common = m.split(u,3*u)
    np.testing.assert_allclose(common[0,:,1],1.)
    np.testing.assert_allclose(common[0,:,::2],3.)
    g = u.copy()
    g[0,:2] = [.5,1.5]
    s = m.split(u,g)
    np.testing.assert_allclose(s[:,:,0],u)
    np.testing.assert_allclose(s[:,:,1],g)
    assert not m.interaction(0*u,u,g,s[:,:,0],s[:,:,1])[0].any()
    with pytest.raises(ValueError):
        m.split(u,u*0)


def test_current_universe(monkeypatch):
    x = pd.DataFrame({'ticker':list('ABCDEFGHIJKLMNOPQ')*3,
                      'date':np.repeat(pd.date_range('2015-04-02',periods=3),17),
                      'ranks_ready':1.,'B':np.arange(1.,52.)})
    x['u'] = x.date-pd.to_timedelta(1+x.index%2,unit='D')
    x.loc[17,'B'] = np.nan
    x.loc[34,'ranks_ready'] = 0.
    model = {(1,t):(None,None,(30,(.5,.5,{},dict.fromkeys([(k,'P') for k in m.K]))))
             for t in x.ticker.unique()}
    def fake(q,h,pair,extra=False):
        a = pd.DataFrame({'v0':q.B})
        for k in m.K:
            a[k] = q.B+k
            a[f'd{k}'] = q.B*2
            a[f'u{k}'] = q.B*3
        return a,[{'k':k,'ticker':t} for t in q.ticker.unique() for k in m.K]
    monkeypatch.setattr(m.base,'adjust',fake)
    def call(q,panel):
        return m.combine(q,1,(None,model,panel))
    all_rows = x.assign(y=1.)
    out,_,active = call(all_rows,x)
    assert list(active)==[True]*17+[False]*34
    assert out.loc[18,5]==out.loc[18,'v0']
    # Drop a peer only from evaluation. Drop/replace all future data from inputs.
    q = all_rows.iloc[[0,6,8]].assign(y=[0.,np.nan,1.e20])
    altered = x.copy()
    altered.loc[17:,'B'] = 50.
    for source in [x,altered,x.iloc[:17]]:
        pd.testing.assert_frame_equal(call(q,source)[0],out.loc[q.index])
    assert not call(q,x.drop(10))[2].any()
    assert not call(q,x.assign(ranks_ready=0.))[2].any()
    with pytest.raises(ValueError):
        call(q,pd.concat([x,x.iloc[:1]]))
