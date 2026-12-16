import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue803 as r


def history(n=40):
    x=np.arange(n)
    v=np.repeat(np.datetime64('2015-03-01')+x,17)
    who=np.tile(np.arange(17),n)
    s=v-1-(who%2)
    z=np.where((who+x.repeat(17))%7==0,3.+.01*who,.8)
    return s,v,who,z


def test_cut():
    s,v,i,z=history()
    cut=v[-1]-5
    def past(outcome):
        ok=v<cut
        return [(s[ok],v[ok],i[ok],outcome[ok])]
    active=np.ones(17,bool)
    a=r.ratios(past(z),cut,active)
    z[v>=cut]=1000.
    np.testing.assert_array_equal(a,r.ratios(past(z),cut,active))
    np.testing.assert_array_equal(a,r.ratios([history(34)],cut,active))
    with pytest.raises(ValueError):
        r.ratios([(s,v,i,z)],cut,active)
    assert r.support(past(z),cut,list(range(17)))[0]['active']
    assert not r.support([],cut,list(range(17)))[0]['active']


def test_identity():
    s,v,i,z=history()
    q=r.ratios([(s,v,i,z)],v[-1]+1,np.ones(17,bool))
    assert np.isclose(q[0,0],(22+z[i==0].sum())/62)
    assert np.isclose(q[0,2],q[0,-1]+6*(z[(i!=0)&(z>2)]-2).mean()/62)
    d=z.reshape(40,17)[:,1:].mean(1)
    np.testing.assert_allclose(q[0,1],r.smooth(d,True))
    z[i==0]=1.
    q2=r.ratios([(s,v,i,z)],v[-1]+1,np.ones(17,bool))
    np.testing.assert_array_equal(q[0,[1,4]],q2[0,[1,4]])
    assert q2[0,2]==q2[0,0]==q2[0,5]
    assert np.isclose(r.smooth(np.array([1.,2.]),True),1+1/(23+2**(-1/22)))


def test_boundary():
    b=np.ones((1,6))
    x=np.array([[1.,4.,4.,4.,1.,1.]])
    m=np.array([1.,.5,2.,5.,.01,5.])
    enabled=np.array([1,1,1,1,1,0],bool)
    (a,f,d),counts=r.generate(b,x,m,enabled)
    np.testing.assert_allclose(a,[[0,0,0,-.125,.5,0]])
    assert f[0,3]<0 and d[0,3]==0
    assert f[0,1]>0 and d[0,1]==f[0,1]
    np.testing.assert_array_equal(counts.sum(0),[1,3,1,1])
    assert (counts[-1]==0).all()
