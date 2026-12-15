from decimal import Decimal as D,localcontext
import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue757 as r


def test_positions():
    days=np.datetime64('2014-01-01')+np.arange(100)
    axis=days[[60]]
    y=np.arange(100,dtype=int)
    for h in (1,5,22):
        a=r.history(days,y,axis,h,False)
        assert list(a[0,:,1])==[60+h-23,60+h-28]
        assert a[0,0,2]==sum(range(38,60))
        assert a[0,1,2]==sum(range(33,55))
        b=y.copy()
        b[60:]=10**8
        np.testing.assert_array_equal(a,r.history(days,b,axis,h,False))
        np.testing.assert_array_equal(a,r.history(days[:60],y[:60],axis,h,False))


def test_break():
    d=r.BROKEN+np.arange(-60,40)
    v=np.ones(len(d),dtype=int)
    a=r.history(d,v,d[[60,61]],22,True)
    assert a[0].min()>0 and a[1].max()==-1
    assert (r.history(d,v*0,d[[60]],1,False)==-1).all()


def test_exposure():
    with localcontext() as ctx:
        ctx.prec=100
        x=np.array([[[[22,2,23],[22,0,21]],[[22,1,22],[22,1,22]]]])
        a=r.inputs(x,np.ones((1,2)))
        assert a[0,0,2]==a[0,0,4]==a[0,0,6]
        assert a[0,0,3]<0 and a[0,0,7]==0
        assert (a[0,1,1:]==0).all()
        assert (r.inputs(x*5,np.ones((1,2))*5)==a).all()


def test_solver():
    with localcontext() as ctx:
        ctx.prec=100
        def slope(y):
            return r.solve([D(1)]*15,[D(0)]*15,[D(y)]*15,[2]*15)
        assert slope(1)==0 and slope(0)==D('.125') and slope(10)==D('-.125')
        x=slope('1.25')
        assert abs(15*(D('1.25')-1/(1+x))/2+22*x)<D('1e-17')
        assert r.fit([],0)==[D(0)]*8
        with pytest.raises(ValueError):
            r.fit([(np.array([0]),np.array([2]),np.array([0]))],2)


def test_gain():
    y=np.arange(34,dtype=float).reshape(2,17)+1.
    z=np.ones((2,17,8))*.5
    with localcontext() as ctx:
        ctx.prec=100
        actions,inc=r.actions(z,[D('.1')]*8)
    xp=np.ones_like(y)
    for row in r.effects(y,y,xp,actions,inc):
        b=actions[row['rule']]
        gain=np.mean(np.log1p(b)-b*y)
        assert abs(gain-row['gain'])<1.e-13
        assert abs(gain-np.mean(np.log1p(.1)-.1*y)-row['benefit']-row['harm'])<1.e-13
