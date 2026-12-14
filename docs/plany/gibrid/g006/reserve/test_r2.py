"""Only synthetic inputs."""
import numpy as np
import pandas as pd
import pytest
from run_r2 import calendar,validate,KEY,COUNT
from switch_r2 import forecast,estimate,metrics


def sample():
    p = pd.MultiIndex.from_product([range(17),pd.date_range('2018-01-03','2018-12-01',freq='7D')],
                                  names=KEY[:2]).to_frame(index=False)
    t = p.date.dt.day+p.ticker
    return p.assign(tp=p.date+pd.to_timedelta(1+p.ticker%3,unit='D'),f=1.,
                    rv=(t%5+1.)/2,g=np.select([t%3==1,t%3==2],[.5,1.5],default=1.))


def test_boundary():
    p = sample()
    t = pd.Timestamp('2018-04-01')
    q = p[(p.date>=t)&(p.date.dt.quarter==2)]
    h = p[p.date<t].copy()
    h.loc[h.date==h.date.max(),'tp'] = t
    a = forecast(h,q,t)
    h.loc[h.tp>=t,['rv','f','g']] = np.nan
    for b in (h,h[h.tp<t],h.sample(frac=1.,random_state=11)):
        pd.testing.assert_frame_equal(a,forecast(b,q.drop(columns=['tp','rv']),t),check_exact=True)
    assert a.date.nunique()==q.date.nunique() and len(a)==len(q)


def test_directions():
    p = sample()
    t = pd.Timestamp('2018-04-01')
    q = p.loc[p.date>=t].assign(g=2.)
    h = p.loc[(p.tp<t)&(p.ticker==0)].iloc[:1].assign(g=2.,rv=20.)
    a = forecast(h,q,t)
    own = a.ticker==0
    m = (20+17)/18
    np.testing.assert_allclose(a.za,np.where(own,(20+17*m)/18,m))
    np.testing.assert_allclose(a.loc[~own,'zb'],1+9.5/18*19/18)
    np.testing.assert_allclose(a.loc[~own,'dc'],(10-np.log(2))/18)
    assert (a[['ua','ub','uc']]==1).all(axis=None)
    for empty in [h.iloc[:0],h.assign(g=.5)]:
        b = forecast(empty,q,t)
        assert (b[['ua','ub','uc']]==0).all(axis=None)
        assert (b[['za','zb']]==1).all(axis=None)


def test_scale():
    p = sample()
    a = estimate(p)
    p[['rv','f','g']] *= 2**15
    b = estimate(p)
    b[['rv','f','g','wa','wb','wc']] /= 2**15
    pd.testing.assert_frame_equal(a,b,check_exact=True)
    ties = a.f.eq(a.g)
    assert (a.loc[ties,['da','db','dc','d','ua','ub','uc']]==0).all(axis=None)


def test_constant():
    a = estimate(sample().assign(rv=1.,g=1.))
    s,c = metrics(a,22)
    assert len(s)==12 and len(c)==20
    assert all(r['gain']==r['reserve']==r['score']==0 and np.isnan(r['used']) for r in s)


def test_weights():
    p = sample()
    a = estimate(p.drop(p[p.ticker==3].iloc[::3].index))
    np.testing.assert_allclose(a.groupby('ticker').weight.sum(),1/17)
    np.testing.assert_allclose(a.groupby(['quarter','ticker']).quarter_weight.sum(),1/17)
    s,c = metrics(a,1)
    for r in s:
        assert r['reserve']>=r['gain'] and r['false_mass']<=r['switch']
        np.testing.assert_allclose(r['K14']-r['oracle'],r['reserve'])
    np.testing.assert_allclose(sum(r['mass'] for r in c),4.)


@pytest.mark.parametrize('h',[1,5,22])
def test_calendar(monkeypatch,h):
    p = sample()[['ticker','date','rv']]
    p.loc[3,'rv'] = 0.
    ref = calendar(p,h)
    monkeypatch.setitem(COUNT,h,len(ref))
    q = ref.assign(rol='val2018',step=2019,f=1.)
    validate(q,ref,h)
    with pytest.raises(AssertionError):
        validate(q.assign(tp=q.tp+pd.Timedelta(days=1)),ref,h)
    with pytest.raises(ValueError):
        validate(q.assign(rol='wrong'),ref,h)
    with pytest.raises(ValueError):
        validate(q.assign(f=np.nan),ref,h)
    with pytest.raises(ValueError):
        validate(q.assign(step=2018),ref,h)
    with pytest.raises(ValueError):
        calendar(pd.concat([p,p]),h)


def test_no_impute():
    p = sample()
    p.loc[0,'rv'] = np.nan
    with pytest.raises(ValueError):
        estimate(p)
