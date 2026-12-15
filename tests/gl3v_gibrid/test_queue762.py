from fractions import Fraction as F
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue762 as r


def test_brackets():
    assert list(r.runs([1,1,0,1,1,0,1,1,0,1,1]))==[(3,5),(6,8)]
    assert not list(r.runs([0,2,r.NA,2,0,1,r.NA,1,0]))
    assert r.local([1,2])==(5,F(3,5),0)
    assert r.local([-2,2])==(8,0,-F(1,2))
    assert r.local([2,-2])==(8,0,F(1,2))
    assert r.invariant([3,0,1,-2,0,9])==r.invariant([3,0,-2,1,0,9])


def test_time():
    for m in (2,3,4,8):
        v=list(range(1,m+1))
        assert not r.peer_time(v,v)
        g=[1]+[0]*(m-1)
        assert not r.peer_time(v,g)  # odd part of a quadratic is linear
        v[-1]+=1
        assert bool(r.peer_time(v,g))==(m>=4)
        assert r.peer_time(v,g)==-r.peer_time(v[::-1],g)
    assert r.donors([([1,1,1,1],11)]*8,0,4) is None
    assert r.donors([([1,1,1,1],11)]*9,0,4)==[40000]*4


def test_measure():
    grid=[0,1,2,3,5,0]
    donors=[([0,1,2,1,2,0],22)]*9
    x=r.measure(grid,39,donors)
    z=r.measure(grid[::-1],39,donors)
    assert x[:12]==z[:12] and x[7]==1 and x[14]!=0
    assert x[12:16]==[-k for k in z[12:16]]
    assert x[16:19]==z[16:19] and abs(x[15]-x[12]*3)<=2
    assert r.measure(grid,39,donors[:-1])[5]==1
    assert r.measure(grid,39,[([0]*6,22)]*10)[6]==1
    assert not any(r.measure([0]*50,0,[])[2:])


def test_close_transition():
    days=pd.to_datetime(['2014-06-02 18:20','2014-06-03 10:00','2014-06-03 10:10',
                         '2014-06-03 10:30','2014-06-03 10:40'])
    bars=pd.DataFrame(dict(timestamp=days,close=[1.,2.,2.,3.,3.]))
    d,z,y=r.price_grid(bars)
    assert z[1,:4].tolist()==[0,r.NA,r.NA,0] and y[0]==0<y[1]
    assert y[1]==round(np.log(2)*1e10)**2+round(np.log(1.5)*1e10)**2
    with pytest.raises(ValueError):
        r.bars('TEST','2019-12-31')


def test_past():
    t=pd.date_range('2015-01-01',periods=50)
    dates=t.to_numpy('datetime64[D]')
    f=r.prior(dates,[1]*len(t),'IRAO')
    assert f[22]==0 and f[-1]==22
    df=pd.DataFrame(dict(ticker=['A']*50,date=t))
    rows=np.arange(50*21).reshape(50,21)
    s=dates[[25]]
    p=r.query(df,rows,s)
    assert p[0,0,0]==24*21
    rows[25:]=100
    np.testing.assert_array_equal(p,r.query(df,rows,s))
    np.testing.assert_array_equal(p,r.query(df.iloc[:25],rows[:25],s))
    f=pd.DataFrame(dict(timestamp=pd.date_range('2014-06-02 10:00',periods=8,freq='10min'),close=[1,1,3,2,5,4,4,4]))
    m=pd.concat([f,f.assign(timestamp=f.timestamp+pd.Timedelta(days=1))],ignore_index=True)
    a=r.price_grid(f)
    b=r.price_grid(m)
    m.loc[8:,'close']=200
    c=r.price_grid(m)
    for z in [b,c]:
        np.testing.assert_array_equal(a[1][0],z[1][0])
        assert a[2][0]==z[2][0]
