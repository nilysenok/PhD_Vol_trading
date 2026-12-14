import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid import opening523 as m
from tests.gl3v_gibrid.test_component522 import example


def sample():
    p = example()
    p['g'] = np.sqrt(p.boundary)*2.
    p['a'] = -p.g/2
    return p


def test_sign():
    p = sample().iloc[:26].copy()
    p.iloc[0,p.columns.get_loc('g')] = np.nan
    p.iloc[2,p.columns.get_loc('a')] = 0.
    p.iloc[3,p.columns.get_loc('a')] = p.g.iloc[3]
    z = m.signals(p)
    assert z.z63.iloc[:23].isna().all() and z.z63.iloc[23]==0
    assert list(z.z5.iloc[2:5])==[0,1,2]
    assert list(z.z22.iloc[2:5])==[1,1,0]


def test_constant():
    p = sample()
    x,b,r = m.dataset(p)
    cut = x.date.iloc[105]
    mod = m.fit((x,b,r),cut)
    q = x.loc[x.date.eq(cut)].copy()
    v = m.adjust(q,1,mod)[0]
    for k in m.K:
        np.testing.assert_allclose(v[k],v[0],rtol=1.e-13)
        assert v[k].lt(v[f'd{k}']).all()
        q[f'z{k}'] = np.nan
    v = m.adjust(q,1,mod)[0]
    for k in m.K:
        assert v[k].equals(v[0]) and v[k].equals(v[f'd{k}'])


def test_matrix():
    i = np.array([0,1])
    g = np.array([.5,.75])
    d,c = m.second(i,i,g,-g,np.ones(2),3)
    assert (d+c>0).all() and d[2,3]==.5 and c[2,3]==0
    assert c[2,0]==-.5/23


def test_future():
    p = sample()
    cut = p.date.iloc[107]
    def run(a):
        u = m.dataset(a)
        q = u[0].loc[u[0].date.eq(cut)]
        model = m.fit(u,cut)
        return pd.concat([m.adjust(q,h,model)[0].set_axis(q.ticker) for h in m.HS])
    v = run(p)
    pd.testing.assert_frame_equal(v,run(p[p.date<=cut]),check_exact=True)
    p.loc[p.date>=cut,['a','g']] *= -1.
    pd.testing.assert_frame_equal(v,run(p),check_exact=True)
