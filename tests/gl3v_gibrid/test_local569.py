"""K572. Control the graph formation date separately from the signal interval."""
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import local569 as m, krug564_566 as runner


def data():
    rng = np.random.default_rng(572)
    names = list('ABCDEFGH')+['IRAO']
    day = pd.date_range('2015-03-01',periods=90)
    g = pd.DataFrame(dict(ticker=np.repeat(names,len(day)),date=np.tile(day,len(names))))
    g['rv'] = rng.uniform(.1,2,len(g))
    g['jump'] = g.rv*rng.choice([0.,.5],len(g))
    return g


def test_graph_and_missing():
    a = np.broadcast_to(np.arange(28.),(2,9,28)).copy()
    a[:,5:] = a[:,5:,::-1]
    a[1,8,2] = np.nan
    ids,group,n,gap = m.rank(a,0)
    assert ids.tolist()==[0] and group.tolist()==[list(range(1,9))]
    assert n[0]==.5 and gap[0]==2.
    a[:,:,23:] = 0.
    np.testing.assert_array_equal(m.rank(a,0)[1],group)
    a[0,5] = a[0,1]
    assert not len(m.rank(a,0)[0])


def test_exclusion():
    raw = data()
    f = m.features(raw)
    assert f.group_ready.iloc[:27].sum()==0
    idx = np.flatnonzero(f.group_ready.iloc[:90])[0]
    raw.loc[idx-4:idx,['rv','jump']] = 0.
    np.testing.assert_array_equal(f.iloc[idx],m.features(raw).iloc[idx])
    day = raw.date.iloc[idx]
    prior = raw[raw.date<=day].reset_index(drop=True)
    pd.testing.assert_frame_equal(m.features(raw).loc[raw.date.eq(day)].reset_index(drop=True),
                                  m.features(prior).loc[prior.date.eq(day)].reset_index(drop=True),
                                  check_exact=True)
    raw.loc[raw.date.eq(day)&raw.ticker.eq('IRAO'),'rv'] = np.nan
    with pytest.raises(ValueError):
        m.features(raw)
    hold = raw.dropna().reset_index(drop=True)
    assert m.features(hold).group_ready.iloc[idx]==0


def test_break():
    raw = data()
    raw.date = raw.date-pd.Timedelta(days=66)
    z = m.features(raw)
    assert z[raw.date.between(m.BREAK,m.BREAK+pd.Timedelta(days=27))].group_ready.eq(0.).all()


def test_order_and_truncation():
    raw = data()
    def get(x):
        g = x.reset_index(drop=True)
        return g[m.KEY].join(m.features(g)).set_index(m.KEY).sort_index()
    old = get(raw)
    new = get(raw.sort_values(['date','ticker'],ascending=[True,False]))
    pd.testing.assert_frame_equal(old,new,check_exact=True)
    day = raw.date.iloc[53]
    prefix = get(raw[raw.date<=day])
    raw.loc[raw.date>day,['rv','jump']] = 0.
    pd.testing.assert_frame_equal(old.loc[prefix.index],get(raw).loc[prefix.index],check_exact=True)
    pd.testing.assert_frame_equal(prefix,old.loc[prefix.index],check_exact=True)


def test_separated():
    y = np.ones((1,8,6))
    y[0,:4] = np.arange(1.,7.)
    j = np.zeros((1,8,5))
    j[0,:4,1:] = y[0,:4,2:]
    v = dict(zip(m.COLUMNS,m.measure(y,j,[.5],[1.])[0]))
    assert [v[m.X[k]] for k in runner.K]==[1.,1.,.8]
    assert [v[m.T[k]] for k in runner.K]==[0.]*3
    assert v['repeat_rate']==.5 and v['mass_gap']==.8
    for k in runner.K:
        assert len(runner.fields(k,'P',m))<=17
