import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import krug585_587 as m


def test_reentry_and_weight():
    p = np.array([[1.,2.,1.],[1.,2.,4.],[1.,2.,1.]])
    v = np.ones_like(p)
    np.testing.assert_array_equal(m.events(p,v),[[1,0,0,1],[0,0,0,1]])
    np.testing.assert_allclose(np.diff(np.log(p),axis=1)**2,np.log(2.)**2)
    v[-1,1:] = [3.,1.]
    assert m.events(p,v)[1,1]
    v[-1,1:] = [1.,3.]
    assert not m.events(p,v)[1,1]
    v[-1] = 0.
    assert not m.events(p,v)[1,3]
    assert not m.events(np.ones_like(p),v)[:,3].any()


def test_reference():
    rng = np.random.default_rng(585)
    p = rng.integers(1,40,(200,51)).astype(float)
    p[rng.uniform(size=p.shape)<.2] = np.nan
    v = rng.integers(0,200,p.shape)
    out = m.events(p,v)
    np.testing.assert_array_equal(out,m.events(2*p,5*v))
    for day,prices in enumerate(p):
        moved = [i for i in range(1,len(prices)) if np.isfinite(prices[i-1:i+1]).all()
                 and prices[i]!=prices[i-1]]
        retrace = [i for i in moved if prices[i] in prices[:i]]
        share = len(retrace)/len(moved)
        if day:
            old = sum(prices[i] in p[day-1] for i in moved)
            ratio = v[day,retrace].sum()/v[day,moved].sum()
            assert out[day-1].tolist()==[share<last,ratio<share-1.e-12,2*old<len(moved),True]
        last = share


def test_no_fills_and_no_future():
    dates = pd.date_range('2015-03-01',periods=35)
    x = pd.DataFrame(dict(date=dates,rv=np.arange(1.,36.),ticker='A'))
    bars = pd.DataFrame(dict(timestamp=np.repeat(dates,4)+pd.to_timedelta([600,610,620,630]*35,unit='min'),
                             close=[1.,2.,1.,1.]*35,volume=1.))
    bars = bars.drop(index=4*24+1)
    result = m.history(x,bars)
    assert result[:22,4].sum()==0
    assert result[22,4]==result[27,4]==1
    assert not result[25:27,4].any()
    for i in [3,22,25,29]:
        early = bars.timestamp<dates[i]
        np.testing.assert_array_equal(m.history(x.iloc[:i],bars[early]),result[:i+1])
        other = bars.copy()
        other.loc[~early,'volume'] *= 10.
        other.loc[~early,'close'] = 1.
        np.testing.assert_array_equal(m.history(x,other)[:i+1],result[:i+1])
