import numpy as np
from models_v2.gl3v.gibrid import queue763 as r


def test_priors():
    dates=r.BROKEN+np.arange(-6,19)
    z=[[2]*50 for _ in dates]
    for i in range(11):
        z[i][1]=r.x.NA
    z[11][2]=r.x.NA
    for i in range(10):
        z[i+12][2]=r.x.NA
    q=r.profile(dates,z,[400]*25)
    assert q[21][0] is None and q[22][0]==10**10
    assert q[22][1]==10**10 and q[22][2] is None
    assert q[:23]==r.profile(dates[:23],z[:23],[400]*23)
    z[22]=[3]*50
    assert q[:23]==r.profile(dates,z,[400]*25)[:23]


def test_v():
    t=np.datetime64('2015-04-01')
    for s,limit in [([0,2,2,0],0),([0,-2,2,0],r.UNIT//2)]:
        a=r.measure(s,8,[],'A',t)
        assert a[3]==limit and abs(a[-2])==limit
    assert not any(r.measure(s,8,[],'A',r.BROKEN))


def test_reverse():
    date=np.datetime64('2015-03-19')
    others=[([0,1,1,1,3,0],22,[1,3,2,1,1,1])]*9
    for m in (2,3,4):
        grid=[0]+[1]*(m-1)+[-3,0]
        total=m-1+9
        a=r.measure(grid,total,others,'Z',date)
        b=r.measure(grid[::-1],total,others,'Z',date)
        for k in [0,1,2,3,5,6,7,10]:
            assert a[k]==b[k]
        for k in [8,9,11,12,13,14,15]:
            assert a[k]==-b[k]
        x=r.x.measure(grid,total,[(g,f) for g,f,h in others])
        assert abs(50*(a[4]-b[4])-2*x[15])<=52
        assert abs(x[15]-(m-1)*x[12])<=m
    assert a[0]==1
    old=others[0]
    assert r.aligned(others+[(old[0],22,[None]*6)],1,5) is None
    assert others==[([0,1,1,1,3,0],22,[1,3,2,1,1,1])]*9


def test_control():
    dates=np.datetime64('2015-06-01')+np.arange(30)
    first=next(t for t in dates if r.sign('X',t,2)!=r.sign('X',t,5))
    grid=[0,1,2,0,1,2,0]
    x=r.measure(grid,10,[],'X',first)
    assert x[-3]==0
    signal=r.x.measure(grid,10,[])[12]
    assert signal**2==(-signal)**2>0


def test_rank():
    with r.mp.workdps(72):
        x=[r.UNIT]*6
        y=[r.UNIT,-r.UNIT]*3
        assert r.exact([x,y])==(2,1,1.)
        assert r.exact([x,y,x])==(2,2,0.)
        rows=np.zeros((8,37),dtype='i8')
        assert r.geometry(rows,'r',1)['n']==0
        rows[:,2]=1
        rows[1,12]=1
        assert r.geometry(rows,'x',0)['rms']==0
