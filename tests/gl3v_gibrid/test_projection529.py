import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import projection529 as p


def brute(z,l,u):
    knots = np.unique(np.r_[0,l,u,np.inf])
    values = []
    for a,b in zip(knots[:-1],knots[1:]):
        keep = (l<=a)&(u>=b)
        x = np.clip((17+sum(z[keep]))/(17+sum(keep)),a,b)
        f = np.clip(x,l,u)
        values.append((x,sum(z/f+np.log(f))+17*(1/x+np.log(x))))
    return min(x for x,v in values if v<=min(t for _,t in values)+1e-10)


@pytest.mark.parametrize('seed',range(5))
def test_exact(seed):
    a = np.random.default_rng(seed)
    z = a.integers(0,200,40)/10
    l = a.integers(1,8,40)/5
    u = l+a.integers(0,3,40)
    for k in (0,1,7,40):
        assert np.isclose(p.optimum(z[:k],l[:k],u[:k]),brute(z[:k],l[:k],u[:k]),atol=1.e-13,rtol=0)
    assert p.optimum(z,l,l)==1.
    with pytest.raises(ValueError):
        p.optimum(z,u,l)


def test_modify_truncate():
    a = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),pd.date_range('2014-06-01',periods=90)],names=p.day.KEY).to_frame(index=False)
    a['rv'] = np.random.default_rng(42).lognormal(size=len(a))
    cut = pd.Timestamp('2014-07-26')
    def at(a):
        x = p.day.design(a)
        x['B5'] = p.short(x)
        z = p.day.labels(x).merge(x[p.day.KEY+['B5']],on=p.day.KEY)
        model = p.fit((x,z,None),cut)
        return np.vstack([p.adjust(x[x.date==cut],h,model)[0] for h in p.day.HS])
    for b in (a[a.date<=cut],a.assign(rv=a.rv.where(a.date<cut,1e9))):
        np.testing.assert_array_equal(at(b),at(a))
