from itertools import combinations
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import krug537_539 as m


def test_direct_pairs_and_permutation():
    rng = np.random.default_rng(540)
    j,u = rng.integers(2,size=(2,31,17)).astype(float)
    j[12:15,2] = np.nan
    u[30,6] = np.nan
    s = m.chance(j,u)
    for i in range(17):
        r,v,missing = [],[],1.
        for k in range(17):
            if k==i or not np.isfinite(j[-1,k]+u[-1,k]):
                continue
            usable = np.isfinite(j[:-1,k]+u[:-1,k])
            p,q = [(1+x[:-1,k][usable].sum())/(2+usable.sum()) for x in (j,u)]
            missing *= 1-p
            r.append(j[-1,k]-p)
            v.append(u[-1,k]-q)
        pairs = list(combinations(r,2))
        np.testing.assert_allclose(s[-1,i,[0,2,3,5]],[len(r)/16,
            sum(a*b for a,b in pairs)/np.sqrt(len(pairs)),np.dot(r,v)/np.sqrt(len(r)),1-missing],atol=1.e-14)
    np.testing.assert_allclose(m.chance(j[:,::-1],u[:,::-1]),s[:,::-1],atol=1.e-14)


def test_current_label_does_not_change_probability_or_own_signal():
    a = np.zeros((3,17))
    p = m.historical(a,a)[0]
    x = m.chance(a,a)
    assert (x[:,:,1]<0).all() and (x[:,:,2]>0).all()
    a[-1,3] = 1
    np.testing.assert_array_equal(p,m.historical(a,a)[0])
    np.testing.assert_array_equal(x[:,3],m.chance(a,a)[:,3])


def test_small_group_and_broken_history():
    a = np.full((2,17),np.nan)
    a[:,0:2] = 0
    z = m.chance(a,a)
    assert np.isnan(z[:,:2]).all() and z[0,2,5]==.75 and z[0,2,0]==2/16
    rv = np.arange(60,dtype=float)
    rv[24] = np.nan
    f = m.flag(rv)
    assert f[23]==1 and np.isnan(f[24:47]).all() and f[47]==1


def test_fixed_requests_with_physical_cut():
    x = pd.MultiIndex.from_product([range(17),pd.date_range('2015-01-01',periods=60)],
                                   names=['ticker','date']).to_frame(index=False)
    rng = np.random.default_rng(537)
    x['broken'] = False
    x['rv'] = rng.random(len(x))
    move = rng.random(len(x))
    t = x.date[49]
    q = x[x.date==t]
    prev = x.date<t
    x.loc[(x.ticker==6)&(x.date==x.date[36]),'broken'] = True
    z = m.signals(x,move,q)
    assert z[6,0]==1 and z[0,0]==15/16
    np.testing.assert_array_equal(z,m.signals(x[prev],move[prev],q))
    x.loc[~prev,'rv'] = -1.
    move[~prev] = np.nan
    np.testing.assert_array_equal(z,m.signals(x,move,q))
