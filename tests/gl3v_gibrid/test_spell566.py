"""K569. Isolate spells, repeated entry and response of amplitude."""
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import episodes566 as t
m = t.spec


def make(event,width=None,mass=None):
    e = np.array(event,float)
    n = len(e)
    a = np.arange(n)/n if width is None else np.asarray(width,float)
    x = np.where(e==1.,.5,0.) if mass is None else np.asarray(mass,float)
    return pd.DataFrame(m.personal(e,a,np.ones(n),x),columns=m.COLUMNS)


def test_runs():
    result = make([1,1,1,1,0,1,1,1,1,np.nan,1,1,0,1])
    assert np.flatnonzero(result[m.OK[5]]).tolist()==[5,6,7,8,13]
    assert np.flatnonzero(result[m.OK[63]]).tolist()==[8]
    assert result.loc[5,m.X[5]]==0.
    assert result.loc[8,m.X[5]]==pytest.approx(np.log(5)*3/14.)
    x = make([0,1,1,1,1],[1,.1,np.nan,.3,.2])
    assert not x.loc[4,m.OK[5]] and not x.loc[4,m.OK[63]]


def test_decay():
    x = make([0,1,1,1,1],[0.,0.,.5,1.,.2],[0.,.5,.25,.25,.5])
    assert x.loc[4,m.X[63]]==pytest.approx(1/12)
    assert x.loc[4,m.T[63]]==pytest.approx(-1/12)
    assert x.loc[4,'dx_mean']==0.
    for a,b in [(np.ones(8)/3,np.arange(8)),(np.arange(8),np.ones(8)/7)]:
        assert m.moments(a,b)[2:]==(0.,0.)


def test_reentry_mask():
    e = np.ones(23)
    e[[0,1,10]] = 0.
    x = make(e)
    assert np.flatnonzero(x[m.OK[22]]).tolist()==[22]
    a = np.array([0,1,10])/23
    b = np.array([0.,1.,1.])
    assert x.loc[22,m.X[22]]==pytest.approx(np.cov(a,b,bias=True)[0,1])
    assert x.loc[22,m.T[22]]==pytest.approx(np.cov(a[::-1],b,bias=True)[0,1])
    assert not make(e,[.2]*22+[np.nan]).loc[22,m.OK[22]]
    e[0] = 1.
    assert not make(e).loc[22,m.OK[22]]


def test_prefix_break_and_peers():
    g = pd.MultiIndex.from_product([pd.date_range(m.BREAK-pd.Timedelta(days=30),periods=60),
                                    ['A','B','C','IRAO']],names=['date','ticker']).to_frame(index=False)
    g['rv'] = 1.
    g['jump'] = .5
    g.loc[g.ticker.eq('A'),'jump'] = 0.
    g.loc[g.date.eq(g.date.min()),['rv','jump']] = 0.
    v = m.features(g)
    i = g.index[g.date.eq(m.BREAK)&g.ticker.eq('B')].item()
    assert v.loc[i,'m_end']==.5
    assert v.loc[i+4,'m_end']==pytest.approx(2/3)
    assert v.loc[i+2,m.OK[5]]==v.loc[i+6,m.OK[5]]==0.
    no_peers = g[~(g.date.eq(m.BREAK)&g.ticker.eq('C'))].reset_index(drop=True)
    assert m.features(no_peers).loc[i,m.OK[5]]==0.
    shifted = v.groupby(g.ticker).shift()
    cut = g.date.iloc[164]
    prefix = g[g.date<=cut].copy()
    prefix.loc[prefix.date.eq(cut),'jump'] = 0.
    check = m.features(prefix).groupby(prefix.ticker).shift()
    pd.testing.assert_frame_equal(check,shifted.iloc[:len(check)],check_exact=True)
    pd.testing.assert_frame_equal(m.features(g[g.date<cut]),v.iloc[:164],check_exact=True)


def test_labels_timing():
    rng = np.random.default_rng(569)
    a = pd.DataFrame(rng.normal(size=(90,len(t.FEATURES))),columns=t.FEATURES)
    a['date'] = pd.date_range('2015-03-01',periods=len(a))
    a['tp'] = a.date+pd.Timedelta(days=22)
    a[list(m.OK.values())] = 1.
    a = a.assign(ticker='A',B=1.,y=1.5,jump=.2,h=22,drop_train=False)
    cut = a.tp.iloc[60]
    a.loc[60:,['y','jump',*m.COLUMNS]] = 99.
    left = t.runner.sample(t.runner.mem.mature((None,a,None),cut),m)
    right = t.runner.sample(a.iloc[:60],m)
    assert left[0]==right[0]==60
    for (k,label),(_,b,res,_) in left[1][3].items():
        assert res<1e-9 and len(b)==({5:13,22:13,63:16}[k]-(label=='V'))
        np.testing.assert_array_equal(b,right[1][3][k,label][1])
