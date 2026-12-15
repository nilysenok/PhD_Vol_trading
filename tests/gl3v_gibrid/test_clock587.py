import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import clock587 as m


def test_scalar_and_reverse():
    rng = np.random.default_rng(587)
    c = rng.integers(20,50,(121,46)).astype(float)
    v = rng.integers(0,40,(121,45)).astype(float)
    actual = m.events(c,v)
    reverse = m.events(c,v[:,::-1])
    np.testing.assert_array_equal(actual,m.events(c*2,v*7))
    def grid(row):
        return [0]+[next(j for j in range(1,46) if 5*sum(row[:j])>=k*sum(row))
                    for k in range(1,5)]+[45]
    for i,(p,w) in enumerate(zip(c,v)):
        def stats(path):
            d = [round(1.e8*np.log(p[b]/p[a])) for a,b in zip(path,path[1:])]
            return sum(x*x for x in d),sum(x*abs(x) for x in d),sum(x*y for x,y in zip(d,d[1:]))
        ej = stats(range(46))[0]
        ec,dc,ac = stats(range(0,46,9))
        ev,dv,av = stats(grid(w))
        er,dr,ar = stats(grid(w[::-1]))
        assert actual[i].tolist()==[ec>ej,ev>er,dc<0,dv<dr,ac>0,av>ar,True,True,False,False]
        assert reverse[i,[1,3,5]].tolist()==[er>ev,dr<dv,ar>av]


def test_volume_and_prices():
    c,v = np.ones((8,46)),np.ones((8,45))
    c[1,9] = 2.
    v[2,14] = 500.
    v[3] = 0.
    c[4,10] = np.nan
    v[5,3] = .25
    v[6,1] = 2**50
    v[7,0] = np.nan
    a = m.events(c,v)
    assert not a[0,:6].any() and not a[1,0] and not a[1,[1,3,5]].any()
    assert m.stats(c[1:2,::9])[0][0]==m.stats(c[1:2])[0][0]>0
    c[1,8] = 1.5
    assert m.events(c,v)[1,0]
    assert a[:2,6].all() and not a[2:,6].any()
    assert a[2,7:].all() and not a[3:,7:].any()
    c[0,1] = 100.
    with pytest.raises(ValueError,match='unsafe'):
        m.events(c,v)


def test_prefix():
    dates = pd.date_range('2015-03-01',periods=35)
    x = pd.DataFrame(dict(date=dates,rv=np.arange(1.,36.),ticker='A'))
    bars = pd.DataFrame(dict(timestamp=np.repeat(dates,46)+pd.to_timedelta(list(range(610,1070,10))*35,unit='min'),
                             close=1.,volume=1.))
    bars.loc[46*34+3,'volume'] = 300.
    bars = bars.drop(index=46*25+1)
    result = m.history(x,bars)
    assert result[:22,6].sum()==0
    assert result[22,6]==result[27,6]==1 and not result[26,6] and not result[35,6]
    assert m.history(x,bars,counts=True).tolist()==[12,0,0]
    for i in [3,22,25,29]:
        early = bars.timestamp<dates[i]
        np.testing.assert_array_equal(m.history(x.iloc[:i],bars[early]),result[:i+1])
        other = bars.copy()
        other.loc[~early,'volume'] = 0.
        other.loc[~early,'close'] = 2.
        np.testing.assert_array_equal(m.history(x,other)[:i+1],result[:i+1])
