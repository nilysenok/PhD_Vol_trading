import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid import index524 as m
from tests.gl3v_gibrid.test_component522 import example


def grid():
    p = example()
    dates = pd.Index(sorted(p.date.unique()))
    rng = np.random.default_rng(524)
    return pd.DataFrame(rng.uniform(10.,11.,(len(dates),51)),index=dates)


def test_energy():
    g = grid().iloc[:4].copy()
    g[:] = 1.
    g.iloc[0,1:] = 2.
    g.iloc[1,50] = 2.
    g.iloc[2,1::2] = 2.
    z = m.path(g)
    assert len(z)==3
    np.testing.assert_allclose(z.z63,[.02,1.,.51])
    np.testing.assert_allclose(z.z22,[0.,0.,1.])
    np.testing.assert_allclose(z.z5,[.02,.02,0.])
    pd.testing.assert_frame_equal(z[m.Z[1:]],m.path(g*8)[m.Z[1:]])
    with pytest.raises(ValueError):
        m.path(g.iloc[::-1])


def test_availability():
    g = grid()
    g.iloc[:23] = g.iloc[0].to_numpy()
    flags = m.indicators(g)
    assert flags.iloc[:22].isna().all(axis=None)
    assert flags.iloc[22].eq(0.).all()
    g.iloc[70] = 1.
    x = m.dataset(example(),m.indicators(g))[0]
    assert x.loc[x.date.eq(g.index[71]),m.Z].isna().all(axis=None)
    assert x.loc[x.date.eq(g.index[70]),m.Z].notna().all(axis=None)


def test_controls():
    g = grid()
    flags = m.indicators(g)
    flags.loc[flags.level.notna(),m.Z[1:]] = 0.
    data = m.dataset(example(),flags)
    x = data[0]
    cut = g.index[108]
    model = m.fit(data,cut)
    q = x[x.date.eq(cut)].copy()
    v = m.adjust(q,22,model)[0]
    for k in m.K:
        assert v[k].equals(v[f'd{k}'])
    q['level'] = np.nan
    w = m.adjust(q,22,model)[0]
    for k in m.K:
        assert w[k].equals(v[0]) and w[f'd{k}'].equals(v[0])


def test_prefix():
    g,p = grid(),example()
    cut = g.index[108]
    def run(a,r):
        data = m.dataset(a,m.indicators(r))
        q = data[0].loc[data[0].date.eq(cut)]
        model = m.fit(data,cut)
        return pd.concat([m.adjust(q,h,model)[0].set_axis(q.ticker) for h in m.HS])
    v = run(p,g)
    pd.testing.assert_frame_equal(v,run(p[p.date<=cut],g[g.index<cut]),check_exact=True)
    g.loc[cut:] = 100.
    p.loc[p.date>=cut,m.core.PARTS+['rv']] *= 10.
    pd.testing.assert_frame_equal(v,run(p,g),check_exact=True)
