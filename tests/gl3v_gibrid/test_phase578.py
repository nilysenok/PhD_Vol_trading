from fractions import Fraction
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import phase578 as p


def test_exact_conditional():
    rng = np.random.default_rng(578)
    valid,d,a,updated = rng.integers(0,2,(4,300,50)).astype(bool)
    d &= updated
    out = p.statistics(valid,d,a,updated)
    for i,(ok,b,y,r) in enumerate(zip(valid,d,a,updated)):
        def gap(m):
            count = int(m.sum())
            if not count:
                return Fraction(0)
            return int(sum(b[m]&y[m]))-Fraction(int(sum(b[m]))*int(sum(y[m])),count)
        j = np.arange(50)
        l,h = ok&(j<25),ok&(j>=25)
        left,right = gap(l),gap(h)
        assert out[i,-1]==1
        assert list(out[i,:6])==[left+right>0,right/int(h.sum())>left/int(l.sum()),
                                 gap(ok&r)>0,*([gap(ok)>0]*3)]
    swapped = p.statistics(*[np.roll(x,25,axis=1) for x in (valid,d,a,updated)])
    assert np.array_equal(swapped[:,[0,2,3]],out[:,[0,2,3]])
    assert not (swapped[:,1]*out[:,1]).any()
    assert (swapped[:,1]!=out[:,1]).any()


def test_between_only_and_unchanged():
    a = (np.arange(50)<25)[None,:]
    ones = np.ones_like(a)
    out = p.statistics(ones,a,a,a)
    np.testing.assert_array_equal(out,[[0,0,0,1,1,1,1]])
    z = np.zeros_like(ones)
    np.testing.assert_array_equal(p.statistics(ones,z,a,z),[[0,0,0,0,0,0,1]])


def test_separated_and_edges():
    cube = np.full((3,4,51),np.nan)
    cube[:,0,23:27] = 4.
    cube[:,1,:26] = 4.
    cube[:,2,[0,1,49,50]] = 5.
    cube[:,3,[0,1,2,49,50]] = 5.
    cube[:,3,49:] = np.array([9,1,1])[:,None]
    actual = p.indicators(cube)
    assert list(actual[:,-1])==[1,0,0,1]
    assert np.isnan(actual[1:3,:6]).all() and not actual[3,:6].any()
    np.testing.assert_equal(actual,p.indicators(cube*np.array([3.,7.,2.])[:,None,None]))
    cube[1,0,0] = 0.
    with pytest.raises(ValueError):
        p.indicators(cube)


def test_personal_lag_physical_truncation():
    t = pd.date_range('2015-03-10',periods=7)
    rng = np.random.default_rng(123)
    grids = {name:pd.DataFrame(rng.uniform(1,2,(7,51)),index=t) for name in p.markets.NAMES}
    q = pd.DataFrame({'date':t[[0,2,4,6]],'ticker':'X'})
    orig = p.lag(q,p.signals(grids))
    assert orig.loc[0,'sync_ready']==0.
    assert orig.iloc[2].equals(p.signals(grids).iloc[2])
    expected = orig.iloc[:3]
    for g in grids.values():
        g.loc[t[3]:] = 10.
    pd.testing.assert_frame_equal(expected,p.lag(q,p.signals(grids)).iloc[:3])
    truncated = {k:g.iloc[:3] for k,g in grids.items()}
    pd.testing.assert_frame_equal(expected,p.lag(q.iloc[:3],p.signals(truncated)))
    truncated[p.markets.NAMES[0]]=next(iter(grids.values())).iloc[[0,1,1]]
    with pytest.raises(ValueError):
        p.signals(truncated)


def test_conditional_coefficients():
    g = pd.DataFrame({'y':[0.,0.,4.,6.],'B':[1.]*4})
    for name in p.tri.FLAGS:
        g[name] = [1.,1.,0.,0.]
    for k in p.K:
        c = p.profile(g,k,None,None,1.)
        assert np.all(c[k,'P'][1][3:5]>0.)
        np.testing.assert_equal(c[k,'P'][1],c[k,'T'][1])
        assert c[k,'V'][1][-1]==0.
