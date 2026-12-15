from decimal import Decimal as D, localcontext
import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue760 as r


def test_order():
    z=np.zeros((1,17,9),dtype='i8')
    z[0,0,4:7]=[10**12,0,2*10**12]
    z[0,1,4:7]=[0,10**12,2*10**12]
    z[0,2,4:7]=[9,9,9]
    x=r.features(z)
    assert x[0,0,3]>0>x[0,1,3] and x[0,0,3]==x[0,1,4]
    assert x[0,0,2]==x[0,1,2]==7/18
    assert not x[0,2:,3:].any()


def test_maturity():
    a=np.arange(17)
    with pytest.raises(ValueError):
        r.fit([(a,a+22,a,a,a,np.ones((17,6)),a>=0)],38)
    assert not np.array(list(r.actions(np.ones((2,17,6)),r.fit([],0)).values())).any()
    g,t=r.w.slopes([D(1)],[D(0)],[D(0)],[1],[0])
    assert t[1]==g and t[0]>g


def test_parents():
    model=r.fit([],0)
    model[0][:]=[D('.125')]*3
    model[1][0][1][0]=D('.125')
    x=np.ones((1,17,6))
    x[0,1,3]=.25
    a=r.actions(x,model)
    assert a['A'][0,0]==.125 and a['L'][0,0]==.25
    assert a['NI0'][0,0]==.375 and a['NS0'][0,1]==.28125


def test_sign():
    with localcontext() as ctx:
        ctx.prec=66
        z=np.array([[1,-1,0]+[1]*14])
        y=np.ones((1,17))
        b=np.array([[.25,-.25,.125]+[0]*14])
        p=r.by_sign(y,y,b,y*0,z)
        np.testing.assert_allclose(p,((np.log1p(b)-b)/17)[0,:3],rtol=1.e-14,atol=0.)
        assert r.by_sign(y,y,b,b,z)==(0.,0.,0.)


def test_cutoff():
    d=r.u.BROKEN+np.arange(-70,40)
    v=np.arange(1,111)
    s=d[[72]]
    a=r.u.window(d,v,s,True)
    assert a[0,0,0]==-1 and a[0,2,1]==70
    k=d<s[0]
    for b in [r.u.window(d[k],v[k],s,True),r.u.window(d,np.where(k,v,0),s,True)]:
        np.testing.assert_array_equal(a,b)
