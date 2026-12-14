import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import grid553 as m
from test_arrival549 import data, build


def sample(r, gap=False):
    first = pd.date_range('2015-03-20 10:00', periods=4, freq='10min')
    dates = pd.date_range('2015-03-23 09:00', periods=1+len(r), freq='10min')
    if gap:
        dates = dates[:-1].append(pd.DatetimeIndex([dates[-1]+pd.Timedelta(minutes=10)]))
    price = np.r_[np.ones(4), np.exp(.1+np.r_[0.,np.cumsum(r)])]
    return pd.DataFrame(dict(timestamp=first.append(dates),open=price,close=price))


@pytest.mark.parametrize('n', [1,2,3,4,5,50])
def test_pairing(n):
    r = np.random.default_rng(n).normal(0,.01,n)
    frame = m.grids(sample(r))
    assert frame.iloc[0].isna().all()
    if n < 3:
        assert frame.iloc[1].isna().all()
        return
    q = frame.iloc[1]
    d = .1**2 + (r*r).sum()
    for phase in (0,1):
        extra = 2*sum(r[i]*r[i+1] for i in range(phase,n-1,2))
        np.testing.assert_allclose(q.iloc[phase],d+extra,atol=1.e-14)
    np.testing.assert_allclose(q.q_concentration,(.1**4+(r**4).sum())/d**2)
    assert m.grids(sample(r,True)).iloc[1].isna().all()


def fixture(panel):
    g,z,_ = build(panel)
    profiles = {}
    for t,b in g.groupby('ticker'):
        x = b.rv.to_numpy()
        profiles[t] = pd.DataFrame(dict(q_even=x*.75,q_odd=x*1.25,
                                       q_gap=.5,q_concentration=.3),index=b.date)
    g = m.augment(g,profiles)
    return g,z.merge(g[m.KEY+m.GRID],on=m.KEY),None


def test_freeze_and_truncation():
    panel = data()
    cut = panel.date[340]
    def run(x):
        table = fixture(x)
        model = m.fit(table,cut)
        old = m.mem.fit(table,cut)
        q = table[0].loc[table[0].date.eq(cut),m.KEY+m.FEATURES].copy()
        q.loc[q.ticker.eq('A'),'q_odd'] = np.nan
        out = []
        for h in m.day.HS:
            v,rows = m.adjust(q,h,model)
            u,_ = m.mem.adjust(q,h,old)
            np.testing.assert_array_equal(v[['v0',0,'d5']],u[['v0',0,'d5']])
            assert (v.iloc[0][[*m.K,'u5','u22','u63']]==v.iloc[0].d5).all()
            assert np.isfinite(v).all(axis=None) and len(rows)==51
            out.append(v.reset_index(drop=True))
        return out
    benchmark = run(panel)
    panel.loc[panel.date.ge(cut),'rv'] *= 1.e8
    for p in (panel,panel.loc[panel.date.le(cut)]):
        for a,b in zip(run(p),benchmark):
            pd.testing.assert_frame_equal(a,b,check_exact=True)


def test_same_grid_units_and_eta():
    panel = data()
    cut = panel.date[340]
    eta = cut-pd.Timedelta(days=63)
    rows = m.mem.mature(fixture(panel),cut).query("ticker=='A' and h==22").copy()
    counts, (c,fit,tau,reg) = m.estimate(rows,cut)
    assert reg is not None
    assert counts == (169,104,41,41)
    rows = rows.loc[m.mem.profile(rows)[0]].copy()
    rows['q_odd'] = rows.q_even
    rows['q_gap'] = 0.
    fixed,raw,choices,grid,unstable = m.decide(rows,fit,tau,reg)
    assert grid.all() and not unstable.any()
    np.testing.assert_array_equal(choices[:,1],choices[:,4])
    scaled = rows.copy()
    scaled[['q_even','q_odd','q_mid','q_old','B','week','incoming','y']] *= 1.e-7
    check = m.decide(scaled,fit,tau,reg)
    np.testing.assert_array_equal(check[2],choices)
    rows = m.mem.mature(fixture(panel),cut).query("ticker=='A' and h==22").copy()
    rows.loc[rows.date.lt(eta)&rows.tp.ge(eta),'y'] *= 1.e6
    new = m.estimate(rows,cut)[1][-1]
    assert reg[0]==new[0]
    for j in (1,2):
        np.testing.assert_array_equal(reg[j][-1],new[j][-1])
