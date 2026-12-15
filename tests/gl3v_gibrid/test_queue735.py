import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue735 as g


def test_rounding():
    assert g.ratio(1,2*10**6)==1
    assert g.ratio(-1,2*10**6)==-1
    assert g.ratio(1,2*10**6+1)==0
    assert g.slope([1,1],[1,2]) is None
    assert g.slope([0,2,4],[1,0,-1])==-500000


def test_hull():
    p=[(0,0),(6,0),(0,6),(1,1),(3,3),(1,1)]
    for i in range(len(p)):
        row=g.replica(p,i)
        assert (row[-1]>row[-2])==(i<3)
        alt=g.replica([(3*x+2*y-8,5*x+y+5) for x,y in p],i)
        assert row[:3]==alt[:3] and tuple(v*7 for v in row[3:])==alt[3:]
    assert g.replica(p,3)==(0,1,2,24,6,6,36,36)
    assert g.replica(p[:3]+[(6,6)],3)==(0,1,2,-36,36,36,36,108)
    assert g.replica([(i,i) for i in range(5)],2) is None


def example():
    return pd.DataFrame(np.tile(np.arange(1.,81.)[:,None],(1,17))*1.e-12,
                        index=pd.date_range('2014-06-01',periods=80),columns=list('ABCDEFGHIJKLMNOPQ'))


def test_history():
    x=example()
    data=list(g.pairs(x))
    assert len(data)==35
    a,f,r,k=data[0][2]
    assert a[0]==g.value(45,737) and f[0]==g.value(46,737)
    assert r[0]==g.value(46,759) and k[0]==g.value(46,253)
    x.iloc[46:,:]=np.nan
    assert list(g.pairs(x))==list(g.pairs(x.iloc[:46]))==data[:1]
    x=example()
    x.iloc[45,8]=np.nan
    assert list(g.pairs(x))[0][0]==data[2][0]
    x.iloc[23:45]=0
    assert not list(g.pairs(x[:46]))


def test_event():
    a=[1,1]+[0]*15
    assert g.event(a,a)==dict(k=2,m=2,z=2,shift=1,lo=0,hi=2,excess=30)
    assert g.event([1]*17,a)['lo']==2


def test_future():
    df=example().stack().rename('rv').rename_axis(['date','ticker']).reset_index()
    more=df.copy()
    more.date+=pd.Timedelta(days=365)
    more.rv=18.
    pd.testing.assert_frame_equal(g.initial(df),g.initial(pd.concat([df,more])))
    with pytest.raises(ValueError):
        g.initial(pd.concat([df,df]))
    df.loc[1,'rv']=-1.
    with pytest.raises(ValueError):
        g.initial(df)
