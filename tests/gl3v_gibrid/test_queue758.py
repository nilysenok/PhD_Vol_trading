from decimal import Decimal as D,localcontext
import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue758 as r


def test_spread():
    a=r.exposure(D('.2'),[D(1)]+[D(0)]*15)
    b=r.exposure(D('.2'),[D('.0625')]*16)
    c=r.exposure(D('.2'),[D('.25')]*4+[D(0)]*12)
    assert a[1]==b[1]==c[1] and a[2]==0 and b[2]==1
    assert a[-1]==-b[-1] and c[2]==D('.8')
    assert r.exposure(D(0),[D(1)]*16)[-1]==0


def test_dates():
    d=np.datetime64('2014-01-01')+np.arange(100)
    y=np.arange(100)+1
    seq=[(d,y,False)]*16+[(d[:-31],y[:-31],False)]
    s=d[[70,80]]
    raw=np.stack([r.z.history(t,x,s,22,ir) for t,x,ir in seq],axis=1)
    g=r.donor_grid(seq,s,22,raw)
    assert g[0,0,0,0,1]==70 and g[0,0,0,16,1]==-1
    assert g[0,0,1,16,1]==65
    short=[(t[t<s[0]],x[t<s[0]],ir) for t,x,ir in seq]
    np.testing.assert_array_equal(g[[0]],r.donor_grid(short,s[[0]],22,raw[[0]]))
    seq2=[(t,np.where(t>=s[0],0,x),ir) for t,x,ir in seq]
    np.testing.assert_array_equal(g[[0]],r.donor_grid(seq2,s[[0]],22,raw[[0]]))
    g[0,0,0,8:]=-1
    ok,z=r.features(g)
    assert not ok[0,0] and not z[0,0].any()


def test_defect():
    d=r.z.BROKEN+np.arange(-60,40)
    raw=[(d,np.ones(len(d),dtype=int),i==1) for i in range(17)]
    s=d[[61]]
    h=np.stack([r.z.history(t,x,s,22,ir) for t,x,ir in raw],axis=1)
    g=r.donor_grid(raw,s,22,h)
    assert g[0,0,0,1,0]==-1 and g[0,0,1,1,0]==22 and (g[0,1]==-1).all()


def test_shrinkage():
    g,t=r.slopes([D(1)],[D(0)],[D(0)],[1],[0])
    assert g==1/D(23) and t[1]==g and t[0]>g
    with pytest.raises(ValueError):
        r.fit([(np.array([1]),np.array([2]),np.array([0]))],2)
    model=r.fit([],0)
    assert not np.array(list(r.actions(np.ones((2,17,2,4)),model).values())).any()


def test_rotation():
    with localcontext() as ctx:
        ctx.prec=66
        model=r.fit([],0)
        model[0][1][0][1][0]=D('.1')
        x=np.ones((1,17,2,4))*.5
        x[0,1,0,0]=.25
        adj=r.actions(x,model)
        assert adj['OS0'][0,1]==.025 and adj['OI0'][0,0]==.05
        y=np.arange(1,18).reshape(1,-1)
        route,logpart,benefit,harm=r.parts(y,np.ones_like(y),adj,'O')
        assert abs(route)<1.e-15
        value=np.log1p(.05)/17-.05/17
        assert abs(benefit+harm-value)<1.e-15
        assert abs(logpart-(np.log1p(.05)-np.log1p(.025))/17)<1.e-15
