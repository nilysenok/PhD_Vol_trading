from fractions import Fraction as F
import numpy as np
from models_v2.gl3v.gibrid import queue789 as r


def test_spectrum_and_noise():
    for n in (1,2,3,7,50):
        for w in (-.5,-.32,0,.5):
            mat=np.eye(n)+w*(np.eye(n,k=1)+np.eye(n,k=-1))
            pred=1+2*w*np.cos(np.pi*np.arange(1,n+1)/(n+1))
            assert min(pred)>0
            np.testing.assert_allclose(np.linalg.eigvalsh(mat),sorted(pred),atol=2e-15)
            a=np.arange(n)-2
            _,m,R,C=r.measure(a.tolist(),int(a@a),22)
            assert m==n-1
            np.testing.assert_allclose((R+w*C)/r.U,np.einsum('i,ij,j',a,mat,a))
    for e in (-5,5):
        assert r.measure([e,-e],2*e*e,22)[3]==-2*e*e*r.U
    assert r.measure([1,r.NA,2],5,22)==[1,0,5*r.U,0]
    assert r.measure([0]*50,0,22)==[1,49,0,0]
    assert r.measure([1],1,0)==[0]*4


def test_constrained():
    assert not r.fit([(1,j,3) for j in range(50)])[2]
    base=[(2,100+j,j) for j in range(22)]
    for x in (base,base+[(2,1000,-200)]):
        w,info,ok=r.fit(x)
        assert ok and w['V']==w['M']
        assert w['D']==(-r.HALF if x==base else 0)
        if x!=base:
            assert info['low']<0<info['high']
        for k in range(len(x)+1):
            t=x[:k]+x[k+1:]
            s=r.stats(t)
            assert r.variance(s,w['D'])<=r.variance(s,0)
            for a in w.values():
                y=[F(b)+a*c for _,b,c in t]
                v=sum((b-sum(y)/len(t))**2 for b in y)/len(t)
                assert v==r.variance(s,a)*r.U**2
    assert r.fit(base[:-1])[0]['V']==0


def test_within():
    x=[(j%3,3*j,j*j%13-6) for j in range(31)]
    u=v=F()
    for k in range(3):
        part=[(a,b) for m,a,b in x if m==k]
        a,b=[F(sum(col),len(col)) for col in zip(*part)]
        u+=sum((p-a)*(q-b) for p,q in part)
        v+=sum((q-b)**2 for p,q in part)
    assert r.within(x)==(u,v)
    assert r.fit(x)[0]['M']==r.project(u,v)


def test_cut():
    d=np.arange(100)
    z=np.stack([d%7>0,d%4,d+5,d%9-5],axis=1)
    for s in [0,1,22,49,90]:
        def get(a,b):
            return r.fit(r.split(a,b,s,s+8)[0])
        x=z.copy()
        x[s:]=1
        assert get(z,d)==get(x,d)==get(z[:s],d[:s])
