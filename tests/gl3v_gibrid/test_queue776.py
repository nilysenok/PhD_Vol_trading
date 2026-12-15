import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue776 as r

U=r.U


def test_rotation():
    def matrix(m):
        out=np.zeros((len(m),len(m)),dtype=int)
        for i,j,length in r.overlaps(m):
            out[i,j]+=length
        return out.tolist()
    assert matrix([1])==[[2]]
    assert matrix([1,1])==[[0,2],[2,0]]
    assert matrix([2,1])==[[2,2],[2,0]]
    q=np.zeros((4,7),dtype='i8')
    q[:,0]=U//2
    q[np.arange(4),[2,3,4,6]]=U//2
    qp,own=r.rotate([range(4)],[r.L*U*a for a in (4,1,1,2)],q)
    np.testing.assert_array_equal(qp[:,[0,1,6]],q[:,[0,1,6]]/U)
    assert qp[0,2]==.25 and qp[1,2]==.5 and qp[2,2]==.5
    assert own.sum()==1.


def test_level():
    q=np.zeros((4,7))
    q[:,0]=1.
    z=np.array([.5,.5,-.5,-.5])
    d=np.array([2.,2.,1.,1.])
    m,pi,h=r.fit(np.ones(4),d,q,q,np.zeros(4),z)
    assert m['V']>0 and abs(m['V']-m['Vn'])<1.e-14
    one=r.predict(z,(m,pi,h))
    two=r.predict(-z,r.fit(np.ones(4),d,q,q,np.zeros(4),-z))
    np.testing.assert_allclose(one,two)
    assert (one[1]>one[0]).all()
    q[:]=1./7
    m,pi,h=r.fit(np.ones(4),d,q,q,np.zeros(4),z)
    assert m['V']<1.e-25 and abs(m['t']-pi@h)<1.e-13


def history():
    s=np.datetime64('2015-01-01')+np.arange(30)
    v=s[:,None]+np.ones((30,17),dtype=int)
    rng=np.random.default_rng(42)
    raw=rng.multinomial(U,[1./7]*7,size=(30,17))
    z=np.ones((30,17,55),dtype='i8')
    z[...,52:]=rng.integers(-U,U,size=(30,17,3))
    y=rng.random((30,17))+.2
    return s,v,raw,z,y


def test_dates():
    s,v,raw,z,y=history()
    cut=s[-2]
    xp=np.ones_like(y)
    names=list(range(17))
    def run(n):
        old=r.sample(s[:n],y[:n],v[:n],z[:n],xp[:n],raw[:n],v[:n]<cut)
        state=r.prepare([old],cut)
        assert state[0]['active']
        return r.apply(names,state,z[26:27],xp[26:27])[0]
    a=run(30)
    z[28:]*=-1
    y[27:]=0.
    raw[27:]=0
    for b in (run(30),run(27)):
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])
    with pytest.raises(ValueError):
        r.prepare([(s,v[:,0],np.zeros(30))],cut)


def test_absent():
    s,v,raw,z,y=history()
    xp=np.ones_like(y)
    names=list(range(17))
    old=r.sample(s,y,v,z,xp,raw,y>0)
    z[0,:,0]=0
    for arch in ([],[old]):
        st=r.prepare(arch,v.max()+1)
        p,stakes,_=r.apply(names,st,z,xp)
        for k in p:
            assert (p[k][0]==1).all()
            if not arch:
                assert (p[k]==1).all()
        for b in stakes.values():
            assert b.max()<=1.e-14
            assert r.effects(y,v,xp,b)['price']>=0.


def test_rounding():
    assert r.ratio(.125,1.)==U//8
    assert r.ratio(1.,3.)==U//3
    with pytest.raises(ValueError):
        r.ratio(1.e-18,1.)
