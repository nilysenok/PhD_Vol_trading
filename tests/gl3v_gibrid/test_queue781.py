import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue781 as r


def sample(n=9):
    u=np.random.default_rng(42).integers(-4,7,(n+2,4))*10**12
    d=np.arange(n)
    return u[:n],u[2:],d,d+2


def test_rebuild():
    a,b,d,t=sample()
    for day,(n,m,c) in zip([-1]+list(np.union1d(d,t)),r.matrices(a,b,d,t)):
        keep=(d!=day)&(t!=day)
        u,v=a[keep].astype(object),b[keep].astype(object)
        assert n==len(u)
        np.testing.assert_array_equal(m,u.T@v)
        np.testing.assert_array_equal(c,n*m-np.outer(u.sum(0),v.sum(0)))
        z=r.numerators(c)
        for i in range(4):
            w=r.numerators(np.delete(np.delete(c,i,0),i,1))
            np.testing.assert_array_equal(np.delete(z[i+1],2+i),w[0])


def test_shift():
    a,b,d,t=sample()
    v=np.arange(4)*10**12
    for (_,_,x),(_,_,y),(_,_,z) in zip(r.matrices(a,b,d,t),
            r.matrices(a+v,b-v,d,t),r.matrices(b,a,d,t)):
        np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(x,z.T)
        np.testing.assert_array_equal(r.numerators(x)[:,2:],-r.numerators(z)[:,2:])


def test_empty():
    for n in (0,1,2,7):
        a,b,d,t=sample(n)
        x,y=r.calculate(a*0,b,d,t,list('ABCD'))
        assert all(q['Z']==0 and q['T']==q['days'] for q in x)
        assert all(q['TJ']==len(np.union1d(d,t)) for q in y)
    with pytest.raises(ValueError):
        r.calculate(a,b,t,d,list('ABCD'))


def test_common():
    u=np.arange(9)[:,None]*np.ones((9,4),int)
    v,n=r.calculate(u,u,np.arange(9),np.arange(9)+2,list('ABCD'))
    assert v[0]['Z']==1 and all(q['Z']==0 for q in v[1:])
    assert v[0]['min_n']==7 and len(n)==20
