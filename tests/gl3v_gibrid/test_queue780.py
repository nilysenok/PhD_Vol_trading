import numpy as np
from models_v2.gl3v.gibrid import queue780 as r


def sample():
    d=np.datetime64('2015-01-01')+np.arange(100)
    z=np.ones((len(d),2))
    return d,z,z.copy()


def test_clocks():
    d,y,f=sample()
    y[4,0]=np.nan
    y[6,1]=0
    z=r.receipts(d,['IRAO','B'],y,f,1)
    assert z[5,0,0]==4 and z[6,1,0]==0 and z[7,1,0]==7
    assert not z[19,0].any()
    assert z[20,0,0]==20
    a,b,c=r.eligible(z,np.arange(30),1)
    assert 5 not in a and 6 not in a and 19 not in a and 20 in b
    assert 21 not in b and 23 not in c
    assert all(len(q)==0 for q in r.eligible(z,np.arange(10),22))


def test_delay():
    d,y,f=sample()
    names=['A','B']
    z=r.receipts(d,names,y,f,22)
    a,b,c=r.eligible(z,np.arange(100),22)
    assert (a[0],b[0],c[0])==(22,45,91)
    assert not z[:,:,1].any()
    y[60:]=81.
    f[60:]=33.
    for n in (100,60):
        np.testing.assert_array_equal(r.receipts(d[:n],names,y[:n],f[:n],22)[:60],z[:60])


def test_projection():
    j=np.array([1,-1])*10**12
    a=np.abs(j)
    w=4*10**24
    assert r.components(a,a)==(w,0,w)
    assert r.components(j,-j)==(0,-w,-w)
    assert r.components(a,-j)==(0,0,0)


def test_cone():
    def case(x,n=22):
        return r.flags('P',[8*n,2*n,n],n,3,2,x,8,4)
    assert case(12)['passed']==case(12)['common']==1
    assert not case(12,21)['passed']
    assert not case(11)['passed'] and not case(13)['passed']
    assert not r.senior('Q',[7,2,1],22)
    assert not r.flags('Q',[40,0,0],22,1,1,1,1,0)['passed']
    assert r.flags('D',[176,44,22],22,3,2,0,6,4)['passed']
    assert not r.flags('D',[176,44,22],22,3,2,0,5,4)['passed']
