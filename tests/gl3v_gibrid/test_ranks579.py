from fractions import Fraction
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug579_581 as m


def test_rank_ties_and_missing():
    a = np.array([[[0.,1.,-1.,-2.,np.nan]]])
    l,p = m.rank_parts(a,np.array([[1,1,1,1,0]],dtype=bool))
    np.testing.assert_equal(l[0,0],[0,0,5,8,0])
    np.testing.assert_equal(p[0,0],[0,5,0,0,0])


def test_exact_products_and_no_self():
    rng = np.random.default_rng(42)
    a = rng.integers(0,20,(5,17,25))
    b = rng.integers(0,20,(5,17,25))
    prod = m.centered(a,b,np.full(5,25))
    for day in range(5):
        for i in range(17):
            other = np.delete(b[day],i,axis=0).sum(0).tolist()
            own = a[day,i].tolist()
            z = sum(x*y for x,y in zip(own,other))-Fraction(sum(own)*sum(other),25)
            assert prod[day,i]==25*z
    b[:,0,:] = 900
    np.testing.assert_equal(m.centered(a,b,np.full(5,25))[:,0],prod[:,0])


def test_opposing_and_permutation():
    data = np.full((2,17,51),100.)
    data[:,0,5:] = 90.
    data[0,1:,5:] = 110.
    data[1,1:,5:] = 90.
    result = m.statistics(data)
    np.testing.assert_array_equal(result[:,0],[[0,1,1,0,1],[1,0,1,1,1]])
    ix = np.roll(np.arange(17),3)
    np.testing.assert_equal(result[:,ix],m.statistics(data[:,ix]*np.arange(1,18)[None,:,None]))


def test_gapped_boundary():
    c = np.full((3,17,51),np.nan)
    c[:,:,[0,1,8,9,25,26,37,38]] = 10.
    c[:,:,8:10] = 20.
    c[0,16,8] = np.nan
    c[1,3,26] = np.nan
    z = m.statistics(c)
    assert np.isnan(z[:2,:,:4]).all() and not z[:2,:,4].any()
    assert z[2,:,4].all() and not z[2,:,:4].any()


def test_clock_lag_trim_and_change():
    t = pd.date_range('2015-03-10',periods=6)
    ts = (t.to_numpy()[:,None]+pd.timedelta_range('10h',periods=51,freq='10min').to_numpy()).ravel()
    rng = np.random.default_rng(23)
    bars = {str(i):pd.DataFrame({'timestamp':ts,'close':rng.uniform(1,2,len(ts))}) for i in range(17)}
    q = pd.DataFrame({'ticker':'4','date':t[[0,1,3,5]]})
    f = m.grid(bars)
    ref = m.lag(q,f)
    assert ref.iloc[0].ranks_ready==0.
    assert ref.iloc[-1].equals(f.loc[(t[3],'4')])
    for g in bars.values():
        g.loc[g.timestamp>=t[4],'close'] = 1.
    pd.testing.assert_frame_equal(ref,m.lag(q,m.grid(bars)))
    cut = {k:g[g.timestamp<t[4]] for k,g in bars.items()}
    pd.testing.assert_frame_equal(ref,m.lag(q,m.grid(cut)))
    cut['3'] = cut['3'].iloc[::-1]
    with pytest.raises(ValueError):
        m.grid(cut)


@pytest.mark.parametrize('const',[True,False])
def test_nested_control(const):
    t = np.repeat([0,1],[13,26])
    x = t if const else np.arange(len(t))%2
    for r in [np.ones(len(t)),np.zeros(len(t)),np.arange(float(len(t))),t*x,x*(1-t)]:
        mean,vals = m.nested(r,t,x)
        assert all((v>0.).all() for v in vals.values())
        for a in range(2):
            assert vals['T'][2*a]==pytest.approx(vals['P'][2*a+x[t==a]].mean())
        if const:
            np.testing.assert_equal(vals['P'],vals['T'])
    mean,vals = m.nested(np.arange(float(len(t))),t*0,x)
    assert vals['P'][2]==vals['P'][3]==mean
