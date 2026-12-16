import itertools
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue815 as r


def test_indifference():
    b=np.ones(4)
    x=np.array([.25,1.,np.nextafter(1.,2.),10.])
    h=r.boundary(b,x)
    np.testing.assert_allclose(h,r.boundary(x,b),rtol=1.e-14)
    np.testing.assert_allclose(h*3,r.boundary(b*3,x*3),rtol=1.e-14)
    np.testing.assert_allclose(h*(1/b-1/x),np.log(x/b),atol=1.e-15)
    for k in (.9,1.1):
        a=h*k*(1/b-1/x)-np.log(x/b)
        np.testing.assert_array_equal(np.sign(a[[0,3]]),np.sign((k-1)*(x[[0,3]]-1)))
    with pytest.raises(ValueError):
        r.boundary(b,b*0)


@pytest.mark.parametrize('z',[[.3,-.6,.5,-.6,.2],[0,.1,.7,.1],[0.,0.,0.,0.,0.]])
def test_permutations(z):
    def s(a):
        return sum(x*y for x,y in zip(a,a[1:]))
    v=np.mean([s([z[0],*p,z[-1]]) for p in itertools.permutations(z[1:-1])])
    x=np.array(z)
    assert r.group(x)==pytest.approx((s(z)-v)/8)
    assert r.group(x)==pytest.approx(r.group(x[::-1]))


def test_spread():
    y=np.ones((1,1,20))
    y[0,0,-2:]=[.5,1.5]
    def u(t):
        return r.signals((None,t,np.array([[True]]),np.zeros((1,1,1),bool)),
                         np.ones((1,1)),False)[0,0,0]
    assert u(y)>0
    assert u(y)==pytest.approx(-3*u(y[...,::-1]))


def example():
    s=np.array(['2015-02-01'],dtype='datetime64[D]')
    names=['IRAO']+list('ABCDEFGHIJ')
    dates=pd.date_range('2015-01-08',periods=35)
    panel=pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),
                            date=np.tile(dates,len(names)),rv=np.arange(len(dates)*11)+1.))
    return panel,names,s


def test_alignment():
    x,n,s=example()
    hist=r.history(x,n,s)
    assert hist[-1][0,1].sum()==9
    assert not hist[2][0,0]
    a=np.ones((1,11))
    m=r.measure(hist,a,a)
    assert tuple(m[0,1,1:5])==(2,9,0,0)
    assert not m[0,0,5:].any()
    x=x[~((x.ticker=='J')&(x.date==pd.Timestamp('2015-01-30')))]
    f=r.measure(r.history(x,n,s),a,a*1.1)
    assert tuple(f[0,1,1:5])==(1,8,1,1)
    assert f[0,-1,2]==0 and not f[...,11:].any()


def test_deletions():
    x,n,s=example()
    hist=r.history(x,n,s)
    h=np.full((1,11),15.)
    base,other=r.signals(hist,h)
    np.testing.assert_allclose(base,r.signals(hist,h,False))
    y=hist[1][0,1:]
    z=(y-15)/(y+15)
    for k in range(20):
        def contrast(a):
            return np.delete(a[15:],k-15).mean()-a[:15].mean() if k>=15 else (
                a[15:].mean()-np.delete(a[:15],k).mean())
        assert other[0,1,2,k]==pytest.approx(contrast(z[1:].mean(0))-contrast(z[0]))
        blocks=[np.delete(v,k%5) if j==k//5 else v for j,v in enumerate(y[0].reshape(4,5))]
        w=[(v-15)/(v+15) for v in blocks]
        j=[(v.mean()-15)/(v.mean()+15)-a.mean() for v,a in zip(blocks,w)]
        assert other[0,1,0,k]==pytest.approx(j[3]-np.mean(j[:3]))
        assert other[0,1,1,k]==pytest.approx(np.mean(list(map(r.group,w))))


def test_prefix():
    x,n,s=example()
    past=x.date<pd.Timestamp(s[0])
    a=r.history(x,n,s)
    x.loc[~past,'rv']=0
    for frame in (x,x[past]):
        for left,right in zip(a,r.history(frame,n,s)):
            np.testing.assert_array_equal(left,right)
    assert not r.history(x,n,s-15)[2].any()


def test_masks():
    a=np.zeros((22,14),int)
    a[:,1]=1
    a[:3,5:8]=[[1,1,2],[-1,0,(1<<20)-1],[1,(1<<20)-1,0]]
    info,passed=r.summarize(a)
    for key in ('flip','lost','stableM','stableP'):
        assert info['U'+key]==1
    assert tuple(passed)==(True,False,False)
