import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue765 as r
from models_v2.gl3v.gibrid.queue762 import bars as read_bars
from models_v2.gl3v.gibrid.queue765 import U


def test_axes():
    assert r.pair(0,0,1)==(U,U,0,U,0)
    assert r.pair(-1,0,1)[:3]==(U,U,0)
    assert r.pair(-1,1,1)[:3]==(-U,U,-4*U)
    assert r.pair(1,10,1)[2]>0
    assert r.pair(2,7,9)[:4]==r.pair(-21,6,81)[:4]
    assert r.pair(10000,0,550)[3]==U//2
    assert r.pair(10000,0,0)[3]==0
    with pytest.raises(ValueError):
        read_bars('X','2019-12-31')


def test_missing():
    a=[1,0,2,0]+[r.NA]*44+[1,2]
    x,p=r.local(a,0)
    assert x[:5]==[2,0,0,1,0] and x[14:16]==[0,2]
    assert p is None and not any(x[8:13])
    a[1]=r.NA
    assert not any(r.local(a,100)[0])
    x,p=r.local([0]*50,1)
    assert x[:6]==[24,1,0,24,0,U] and not any(p[2])


def test_market():
    a=[1]*24+[0]*26
    b=[0]*24+[1]*26
    donor=r.local(a,15)
    data={j:donor for j in range(9)}
    assert r.day(data)[0][2]==8 and not any(r.day(data)[0][25:])
    data[9]=r.local(b,15)
    x=r.day(data)[9]
    assert x[2]==9 and x[25:29]==[-4*U,4*U,-U,U] and x[31]==-2*U
    data[10]=r.local([r.NA]+b[1:],10)
    assert r.day(data)[9]==x and r.day(data)[10][2]==0


def test_weak():
    x=[1,0,1,0]+[r.NA]*46
    v=r.local(x,100)[0]
    assert v[7]==-2*U and v[12]>0
    assert v[13]==U and v[24]==U//2
    assert v[23]==0
    assert r.cov([U,0],[0,U])==-U//4


def test_close_transition():
    days=pd.to_datetime(['2014-06-02 18:20','2014-06-03 10:00','2014-06-03 10:10',
                         '2014-06-03 10:30','2014-06-03 10:40'])
    bars=pd.DataFrame(dict(timestamp=days,close=[1.,2.,2.,3.,3.]))
    d,z,y=r.price_grid(bars)
    assert z[1,:4].tolist()==[0,r.NA,r.NA,0] and y[0]==0<y[1]
    assert y[1]==round(np.log(2)*1e10)**2+round(np.log(1.5)*1e10)**2
    with pytest.raises(ValueError):
        read_bars('TEST','2019-12-31')


def test_past():
    t=pd.date_range('2015-01-01',periods=50)
    dates=t.to_numpy('datetime64[D]')
    f=r.prior(dates,[1]*len(t),'IRAO')
    assert f[22]==0 and f[-1]==22
    df=pd.DataFrame(dict(ticker=['A']*50,date=t))
    rows=np.arange(50*32).reshape(50,32)
    s=dates[[25]]
    p=r.query(df,rows,s)
    assert p[0,0,0]==24*32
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
