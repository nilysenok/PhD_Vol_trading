from fractions import Fraction as F
import numpy as np
from models_v2.gl3v.gibrid import queue759 as r


def test_signed_products():
    for length in (4,45,66):
        c=[r.S*(-1)**i*(i%3) for i in range(length)]
        direct=sum(a*b*round(r.S*r.kernel(i+j)) for i,a in enumerate(c) for j,b in enumerate(c))
        assert direct==r.square(c)


def test_opposite():
    a=[(22,1)]*44
    a[0]=(22,3)
    a[21]=(22,0)
    assert r.compute(a,1)[4]>r.compute(a,1)[5]
    a[21]=(22,3)
    assert r.compute(a,1)[4]<r.compute(a,1)[5]
    for h in (1,5,22):
        p=r.compute(a,h)
        assert [round(x*r.UNIT) for x in r.exact(a,h)]==p
        assert p[6]>p[4]


def test_kernel():
    for h in (1,5,22):
        c=r.impulse([1]+[0]*43,h)
        assert c[0]==int(h==22)
        k=h+45
        actual=sum(r.w(j-23)-r.w(j-1) for j in range(k,k+500))
        omitted=F(1,k+500-22)-F(1,k+500)
        assert actual+omitted==F(1,h+23)-F(1,h+45)
    assert r.smooth(1)==-F(22,23)
    lam=F(2,23)
    for j in range(2,12):
        assert r.smooth(j)==(1-lam)*r.smooth(j-1)+22*lam*(r.w(j-2)-r.w(j-1))


def test_basis():
    p=[(22,1)]*44
    p[0]=(22,3)
    value=r.exact(p,22)
    assert value[2]==F(1,4) and value[1]==F(1,2) and value[-1]==F(1,4)
    assert value[6]>value[4]
    # A missing future component can add variance with zero mean.
    assert sum((value[2]+j)**2 for j in (-1,1))/2==value[2]**2+1
    assert not any(r.compute([(-1,-1)]*44,1))


def test_trim():
    days=r.BROKEN+np.arange(-70,40)
    v=np.arange(1,111)
    s=days[[65,66,71,93,94]]
    a=r.window(days,v,s,True)
    assert (a[0]==-1).all() and (a[1]>0).all()
    assert a[2,0,0]==-1 and a[3,0,0]==-1 and a[4,0,0]>0
    for i,origin in enumerate(s):
        old=days<origin
        np.testing.assert_array_equal(a[[i]],r.window(days[old],v[old],s[[i]],True))
        np.testing.assert_array_equal(a[[i]],r.window(days,np.where(old,v,0),s[[i]],True))
    assert (r.window(days,v*0,s,False)==-1).all()


def test_rank():
    with r.mp.workdps(65):
        rows=np.zeros((30,9),dtype='i8')
        assert list(r.geometry(rows))==[(1,1,0.)]*4
        assert all(u==v+1 and t>1.e-6 for u,v,t in r.geometry(np.random.default_rng(42).integers(0,r.UNIT,rows.shape)))
