import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import delayed584 as m


def test_constant_and_countermoves():
    y = np.arange(1.,6.)[None,:]
    z = np.zeros_like(y)
    np.testing.assert_array_equal(m.contributions(y,y,y,z),[[0.,0.,0.]])
    fast = np.full_like(y,2.)
    slow = np.ones_like(y)
    np.testing.assert_allclose(m.contributions(fast,slow,y,z),[[1.5-np.log(2.),0.,0.]])
    changes = np.full_like(y,5.)
    x = m.contributions(y,slow,changes,y)
    v = m.contributions(y,slow,changes,y[:,::-1])
    assert x[0,0]==v[0,0] and x[0,2]>0 and v[0,2]<0
    np.testing.assert_allclose(x[:,1],-x[:,2])
    np.testing.assert_allclose(x,m.contributions(y*2,slow*2,changes*2,y*2))


def simulation():
    rng = np.random.default_rng(584)
    t = pd.date_range('2015-03-01',periods=90)
    rv = rng.uniform(.0001,.001,size=len(t))
    return pd.DataFrame(dict(date=t,ticker='IRAO',rv=rv,jump=rv*rng.random(len(t))))


@pytest.mark.parametrize('h',m.HS)
def test_individual_maturities(h):
    df = simulation()
    x = m.history(df,h)
    assert not x[:27+h,-1].any() and x[27+h:,-1].all()
    for s in (27+h,60,78):
        old = df.iloc[:s]
        np.testing.assert_array_equal(m.history(old,h),x[:s+1])
        altered = df.copy()
        altered.loc[s:,'rv'] *= 10.
        np.testing.assert_array_equal(m.history(altered,h)[:s+1],x[:s+1])
        w = old.rv.to_numpy()[-27-h:][::-1][None,:]
        a,b = m.experts(w,h)
        for j in range(1,6):
            target = s-j
            issue = target-h
            assert np.isclose(a[0,j-1],df.rv.iloc[issue-5:issue].mean(),rtol=1.e-14,atol=0.)
            assert np.isclose(b[0,j-1],df.rv.iloc[issue-22:issue].mean(),rtol=1.e-14,atol=0.)
        y = old.rv.iloc[-5:].to_numpy()[::-1][None,:]
        z = old.jump.iloc[-5:].to_numpy()[::-1][None,:]
        u = m.contributions(a,b,y,z)
        exact = ((y/b-np.log(y/b))-(y/a-np.log(y/a))).mean()
        assert abs(u.sum()-exact)<1.e-14
        assert x[s,0]==(w[0,:5].mean()>w[0,5:22].mean())
        np.testing.assert_array_equal(x[s,1:4],((2*x[s,0]-1.)*u[0]>1.e-12))
    df.loc[50,['rv','jump']] = 0.
    assert not m.history(df,h)[51:51+27+h,-1].any()
    with pytest.raises(ValueError):
        m.history(df.iloc[::-1],h)
