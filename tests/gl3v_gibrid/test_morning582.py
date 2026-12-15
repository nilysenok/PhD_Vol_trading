import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug582_584 as m

NAMES = list('ABCDEFGHIJKLMNOPQ')
DATES = pd.date_range('2015-01-01',periods=33)
S = DATES[-3]


def inputs():
    ix = pd.MultiIndex.from_product([NAMES,DATES],names=m.KEY)
    x = ix.to_frame(index=False).assign(rv=np.tile(np.arange(1.,34.),17),broken=False)
    obs = pd.DataFrame(1.,index=ix.swaplevel(),columns=m.FIELDS)
    return x,obs


def test_s_before_each_name():
    x,obs = inputs()
    def get(x,obs):
        return m.queries(m.state(x,obs),[S],NAMES)
    expected = get(x,obs)
    assert (expected.B==19.5).all()
    for names in [NAMES,*[[name] for name in NAMES]]:
        mask = x.ticker.isin(names)&x.date.ge(S)
        pd.testing.assert_frame_equal(get(x[~mask],obs[~mask.to_numpy()]),expected,check_exact=True)
        changed = x.copy()
        changed.loc[mask,'rv'] *= 1.e8
        other = obs.copy()
        other.loc[mask.to_numpy()] = 0.
        pd.testing.assert_frame_equal(get(changed,other),expected,check_exact=True)


def test_lag_and_missing():
    x,obs = inputs()
    x = x[~(x.ticker.eq('B')&x.date.eq(S-pd.Timedelta('1d')))].copy()
    x.loc[x.ticker.eq('C')&x.date.eq(S-pd.Timedelta('2d')),'rv'] = 0.
    x.loc[x.ticker.eq('D')&x.date.eq(S-pd.Timedelta('5d')),'broken'] = True
    obs = obs.drop((S-pd.Timedelta('1d'),'E'))
    hist = m.state(x,obs)
    p = m.queries(hist,[S],NAMES).set_index('ticker')
    assert p.loc['B','B']==18.5
    assert p.loc[['C','D'],'B'].isna().all()
    assert p.loc['E','ranks_ready']==0.
    assert m.queries(hist,[DATES[0]],NAMES).B.isna().all()
    with pytest.raises(ValueError):
        m.queries(hist,[S],NAMES[:-1])
    with pytest.raises(ValueError):
        m.state(x.iloc[::-1],obs)


def test_single_request(monkeypatch):
    x,obs = inputs()
    hist = m.state(x,obs)
    q = m.queries(hist,[S],NAMES)
    def fallback(g,*args):
        return pd.DataFrame({'v0':g.B,**{v:g.B for k in m.K for v in [k,f'u{k}',f'd{k}']}}),[]
    monkeypatch.setattr(m.base,'adjust',fallback)
    params = {}
    for i,t in enumerate(NAMES):
        w = {(k,label):(None,np.repeat((i+1.) if label=='P' else 1.,10))
             for k in m.K for label in ('P','T')}
        params[1,t] = None,None,(30,(.5,.5,{},w))
    model = {1:pd.DataFrame(index=NAMES)},params,hist
    a = m.adjust(q,1,model)[0]
    b = m.adjust(q.iloc[[0]],1,model)[0]
    pd.testing.assert_frame_equal(a.iloc[[0]],b,check_exact=True)
    np.testing.assert_allclose(b[5],19.5*9.)
    np.testing.assert_allclose(b[63],19.5*9.5)
    np.testing.assert_allclose(b[22],19.5/9.)
    with pytest.raises(AssertionError):
        m.adjust(q.assign(B=1.),1,model)
