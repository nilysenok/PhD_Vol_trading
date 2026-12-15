from decimal import Decimal as D
import numpy as np
from models_v2.gl3v.gibrid import queue756 as r


def build(n=80):
    days=np.datetime64('2014-01-01')+np.arange(n)
    return [(days,np.arange(n,dtype=int)+1,False) for i in range(17)]


def test_shape():
    raw=build()
    axis=raw[0][0]
    a=r.current(raw,axis)
    y,status=r.settle(raw,axis,a)
    assert (y[:,:,:3]==0).all()
    assert (status[50]==4).all() and (status[51]==2).all()
    raw[0][1][:]=np.arange(80)**2
    raw[1][1][22+23]+=8
    b=r.current(raw,axis)
    y,_=r.settle(raw,axis,b)
    assert list(y[22,0])==[-22,-22,-22,1]
    assert list(y[22,1])==[0,176,0,1]


def test_donors():
    raw=build()
    s=raw[0][0]
    a=r.current(raw,s[:30])
    short=[(d[:30],x[:30],b) for d,x,b in raw]
    np.testing.assert_array_equal(a,r.current(short,s[:30]))
    raw[-1][1][30:]=0
    np.testing.assert_array_equal(a,r.current(raw,s)[:30])
    nofuture=[(d[:30],y[:30],b) for d,y,b in raw[:8]]+raw[8:]
    x=r.current(nofuture,s)
    assert x[29,16,2]==16 and x[30,16,2]==8
    assert (x[30,:8]==-1).all()
    y,status=r.settle(nofuture,s,x)
    assert (status[29,:8]==2).all()
    assert r.signals(x[29])[16][-1]>0


def test_broken():
    raw=build()
    d=raw[0][0]
    days=d+(r.BROKEN-d[36])
    a=[(days,y,i==3) for i,(_,y,_) in enumerate(raw)]
    known=r.current(a,days)
    y,status=r.settle(a,days,known)
    assert status[22,3]==3 and status[36,3]==0 and status[58,3]==0
    assert status[59,3]==2 and status[36,4]==4


def test_contrasts():
    m=r.summary([(0,2,[D(2)],list(map(D,[1,5,3]))),
                 (1,1,[D(1)],list(map(D,[1,2,1])))],0,3)
    assert m['d18']==4.5 and m['d28']==2.5
    assert m['m18']==.5 and m['stable']
    assert not r.summary([],0,3)['stable']


def test_zero():
    raw=build()
    raw[0][1][:22]=0
    raw[1][1][22]=0
    a=r.current(raw,raw[0][0])
    assert (a[22,0]==-1).all() and r.signals(a[22])[1][1]>0
