import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue811 as r

R=[5,6,4,5,1]
D=[5,5,3,5,1]
U=[5,7,5,5,1]
N=[5,5,5,5,1]
B=[5,7,3,5,1]
X=[5,5,3,3,1]
Y=[5,7,5,7,1]


def code(a,b,c):
    return r.classify(*(np.array([x],float) for x in (a,b,c)))[0].tolist()


def test_states():
    assert code(R,D,U)==[6,-1,1]
    assert code(R,D,[6,6,4,4,1])==[7,-1,1]
    assert code(R,D,B)==[4,-1,1]
    assert code(R,B,D)==[4,0,0]
    assert code(R,D,Y)==[3,-1,1]
    assert code(R,[3,6,3,5,1],N)==[2,0,0]
    assert code(N,D,N)==[1,0,0]
    for v in ([5,7,6,6,1],[5,7,5,5,0],[5,7,5,np.nan,1]):
        assert code(N,D,v)==[0,0,0]
    assert code(B,D,U)==[13,0,0]


@pytest.mark.parametrize('b,bar,own,other,first',[(D,X,X,Y,1),(U,Y,Y,X,5)])
def test_duration(b,bar,own,other,first):
    for j,(z,t) in enumerate([(b,N),(bar,N),(bar,own),(bar,other)]):
        assert code(R,z,t)[2]==first+j


def tape(x):
    bars=pd.DataFrame(x,columns=['open','high','low','close','volume'])
    bars['timestamp']=pd.date_range('2015-01-19 10:00',periods=len(x),freq='10min')
    return bars


def test_cycle():
    a=[R,D,U,R,U,N,R,N,D,R]
    b=[R,U,D,R,N,U,R,D,N,R]
    summaries=[]
    for x in [a,b]:
        f=r.personal(np.array(['2015-01-19'],dtype='datetime64[D]'),tape(x),
                     np.array(['2015-01-20'],dtype='datetime64[D]'))
        d,_=r.summarize(f[:,::3],np.zeros((1,4),int))
        summaries.append(d)
        mat=np.array([d[k] for k in r.LABEL[5:]]).reshape(3,3)
        assert np.all(mat.sum(0)==1) and np.all(mat.sum(1)==1)
        np.testing.assert_array_equal(mat+mat.T,1-np.eye(3))
    assert summaries[0]['A']==summaries[1]['B']==1
    assert summaries[0]['B']==summaries[1]['A']==0
    assert summaries[0]['ow']==summaries[1]['ow']==1


def test_causality():
    d=np.arange('2015-01-19','2015-01-22',dtype='datetime64[D]')
    old=tape([R,D,U])
    bars=pd.concat([old.assign(timestamp=old.timestamp+pd.Timedelta(days=k)) for k in range(3)])
    f=r.personal(d,bars,d)
    assert f[0,0,0]==-1 and f[1,0,1]==6 and not f[2,:,1:].any()
    bars.loc[bars.timestamp>='2015-01-20','high']=555
    np.testing.assert_array_equal(f,r.personal(d,bars,d))
    np.testing.assert_array_equal(f[1],r.personal(d[:1],old,d[1:2])[0])
    assert not r.personal(d,old.drop(index=1),d)[1,:,1:].any()


def test_peers():
    f=np.zeros((1,11,3,4),dtype=int)
    f[:,:,:,1]=3
    f[:,0,2,2]=-1
    f[:,1:,0,2]=1
    f[:,10,:,0]=2
    assert r.coincident(f)[0,0].tolist()==[3,27,9,-9]
    f[:,1,0,1]=1
    assert r.coincident(f)[0,0].tolist()==[1,9,0,0]
    assert r.coincident(f)[0,10].tolist()==[0,0,0,0]


def test_two_sides():
    f=np.zeros((2,2,4),int)
    f[:,:,3]=[[1,6],[2,5]]
    d,_=r.summarize(f,np.zeros((2,4),int))
    assert d['tw']==2 and d['tp']==d['tm']==1 and d['ow']==0
