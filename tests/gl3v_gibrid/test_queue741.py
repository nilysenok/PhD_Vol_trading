import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue741 as a


def test_graph():
    s=np.array([0,1,1,2,3])
    i=np.array([2,2,3,3,5])
    assert a.graph(s,i)[:2]==(4,2)
    assert a.graph(s,np.array([2,2,3,3,2]))[:2]==(4,1)
    with pytest.raises(ValueError):
        a.graph(s,[2,2,2,3,3])


def test_boundary():
    assert not a.stable(np.array([1.,1.e-10,0.]))
    assert a.stable(np.array([1.,0.]))
    with pytest.raises(ArithmeticError):
        a.rank(np.array([1.,1.e-8]))
    assert a.rank(np.array([1.,0.]))==1


def test_identity():
    j=np.repeat(np.arange(4),3)
    i=np.tile(np.arange(3),4)
    w=np.ones(12)/3.
    u=np.array([1.,0.,0.,-1])[j]
    v=np.array([1.,1.,-2.])[i]*np.array([1.,-1.,1.,-1.])[j]
    cols=np.column_stack([u/np.linalg.norm(u),v/np.linalg.norm(v)])
    out=a.special(j,4,1,w,i,cols,u[:,None],{})
    assert out['dim']==2 and out['q']==1 and out['grank']==3


def test_overfit():
    z=dict(A=np.array([1.,0.]),B=np.array([-1.,0.]),C=np.array([0.,1.]))
    u=dict(A=np.array([1.,0.]),B=np.array([-1.,4.]),C=np.array([0.,1.]))
    p,q,r=list(a.pairs(z,u,np.ones(2)/2))
    assert p['sign']==-1 and p['diff'] and p['match']
    assert not q['match'] and not r['match']


def test_dates():
    s=np.arange(5)
    x=np.arange(5)
    def f(m,end):
        return a.graph(s[:len(m)][s[:len(m)]<end],m[:end])[:2]
    assert f(x[:4],4)==f(x,4)
    x[-1]=0
    assert f(x,4)==(4,4)
    with pytest.raises(ValueError,match='maturity'):
        a.measure([(s,s+1,np.ones(5),x,np.zeros((5,48)))],5,None,None,None,{},dict(summary=[]))
