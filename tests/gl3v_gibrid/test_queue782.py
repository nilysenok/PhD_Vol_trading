from itertools import product,combinations
import numpy as np
from models_v2.gl3v.gibrid import queue782 as r


def simple(a,b,d,t):
    value=np.zeros(b.shape[1:]+(2,),object)
    sep=value.copy()
    k=0
    for i,j in combinations(range(len(d)),2):
        u=a[i]-a[j]
        v=b[i]-b[j]
        m=len(u)
        w=np.stack([(sum(u)-u[:,None])*v,(m*u[:,None]-sum(u))*v],axis=2)
        value+=w
        if len({d[i],d[j],t[i],t[j]})==4:
            sep+=w
            k+=1
    return value,sep,k


def test_exact():
    rng=np.random.default_rng(42)
    a=rng.integers(-20,21,(10,4)).astype(object)*r.U
    b=rng.integers(-20,21,(10,4,5)).astype(object)*r.U
    for n,h in [(0,2),(1,1),(2,1),(2,2),(7,1),(10,3)]:
        d=np.arange(n)
        t=d+h
        z,w,p,c,size,low,bad=r.aggregate(a[:n],b[:n],d,t)
        full,sep,k=simple(a[:n],b[:n],d,t)
        np.testing.assert_array_equal(z,full)
        np.testing.assert_array_equal(w,sep)
        assert k==p-c and c==max(0,n-h)
        wrong=np.zeros_like(bad)
        least=k
        for day in set(t)|set(d):
            ix=np.flatnonzero((d!=day)&(t!=day))
            _,s,nk=simple(a[ix],b[ix],d[ix],t[ix])
            least=min(least,nk)
            wrong+=s.sum(0)*sep.sum(0)<=0
        np.testing.assert_array_equal(wrong,bad)
        assert low==least


def test_independent():
    for h in (1,2):
        total=0
        for u in product((-1,1),repeat=h+2):
            a=np.array([[x,-x] for x in u],object)
            total+=r.project(a[0]-a[1],(a[h]-a[h+1])[:,None])[:,0,1].sum()
        assert total==(-4*8 if h==1 else 0)


def test_precision():
    a=np.ones(3)
    y=np.array([1.,2.,3.])
    z=r.decompose(y,r.precision(a,a),(y-1)*r.U)
    assert not z[:,[2,4]].any()
    z=r.decompose(y,r.precision(a,2*a),(y/2-1)*r.U)
    assert z[:,2].any() and not z[:,4].any()
    f=np.array([1.,3.,7.])
    op=r.precision(a,f)
    b=[round(r.Fraction(int(x),int(t))*r.U)-r.U for x,t in zip(y,f)]
    z=r.decompose(y,op,b)
    assert (z[:,4]!=0).all()
    np.testing.assert_array_equal(z[:,0],z[:,1]+z[:,2]+z[:,4])
