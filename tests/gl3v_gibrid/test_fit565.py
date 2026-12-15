"""K568. Training and validation use identical support for three controls."""
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import turnover565 as t

r = t.runner
m = t.spec


def example():
    rng = np.random.default_rng(568)
    x = pd.DataFrame(rng.normal(size=(90,len(t.FEATURES))),columns=t.FEATURES)
    x['date'] = pd.date_range('2015-03-01',periods=len(x))
    x['tp'] = x.date + pd.Timedelta(days=22)
    x[list(m.OK.values())] = 1.
    x.loc[::4,m.OK[22]]=0.
    y = np.exp(x[m.X[22]]/3)
    return x.assign(ticker='A',B=1.,y=y,jump=.2*y,h=22,drop_train=False)


def test_past_and_support(monkeypatch):
    x = example()
    cut = x.tp.iloc[60]
    def learned(block):
        return r.sample(r.mem.mature((None,block,None),cut),m)
    params = learned(x)
    q = x.tail(8).copy()
    x.loc[x.tp>=cut,['y','jump',*m.COLUMNS]]=10.
    assert params[1][2]=={5:60,22:45,63:60}
    for _,state in [learned(x),learned(x[x.tp<cut].copy())]:
        for k,label in state[3]:
            np.testing.assert_array_equal(r.predict(q,state,k,label,m)[0],r.predict(q,params[1],k,label,m)[0])
    monkeypatch.setattr(r.mem,'fallback',lambda *args:(np.full(len(q),.5),params))
    out,_ = t.adjust(q,22,(None,None))
    miss = q.index[q[m.OK[22]].eq(0)]
    for key in (22,'d22','u22'):
        assert out.loc[miss,key].eq(out.loc[miss,'v0']).all()


@pytest.mark.parametrize('k,width',[(5,13),(22,17),(63,17)])
def test_roles_and_augmented_fit(k,width):
    x = example()
    n,s = r.sample(x,m)
    g = x[x[m.OK[k]].eq(1.)]
    for label in ('P','V','T'):
        cols = r.fields(k,label,m)
        assert len(cols)==width-(label=='V')
        assert (m.T[k] in cols)==(label=='T') and (m.X[k] in cols)==(label=='P')
        par,beta,_,prior = s[3][k,label]
        assert prior==0.
        design = r.normalize(g[cols].to_numpy(),par)[0]
        ratio = g.y.to_numpy()/(s[0]+s[1])
        w = np.sqrt((1.+ratio)/2.)
        a = np.vstack((w[:,None]*design,np.sqrt(22.)*np.eye(len(cols))))
        b = np.r_[w*(ratio-1.)/(ratio+1.),np.zeros(len(cols))]
        np.testing.assert_allclose(np.linalg.lstsq(a,b,rcond=None)[0],beta,atol=1.e-14,rtol=1.e-12)
