import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue743 as r


def history():
    day=np.arange(100)
    j=day%17
    raw=np.tile([22,22,10,3,1,2,6,0,0,1],(len(day),1))
    path=np.ones((len(day),23),int)
    path[:,22]=3
    return (day,day+22,j,raw,path)


def test_orientation():
    a=history()
    b=(*a[:-1],a[-1].copy())
    b[-1][:,[-1,-2]]=a[-1][:,[-2,-1]]
    for base in 'RO':
        np.testing.assert_array_equal(r.center(a,base)[0],r.center(b,base)[0])
        for sig in 'FDW':
            t=r.fit(a,base,sig,'T')[0]
            j=r.fit(a,base,sig,'J')[0]
            assert t*j>0
            assert t==r.fit(b,base,sig,'T')[0]
            assert j==-r.fit(b,base,sig,'J')[0]


def test_empty():
    past=r.history({22:[]},22,0)
    assert (r.center(past,'R')[0]==.5).all()
    assert r.fit(past,'O','W','J')[0]==0.
    with pytest.raises(ValueError):
        r.history({22:[history()]},22,100)


def test_cap():
    pair,d,n=r.distribute(np.array([.2,.7,.5]),np.array([.5,-.4,.5]))
    np.testing.assert_allclose(pair,[[0,.4],[1,.4],[0,1]])
    assert n==2
    z=r.measure(np.arange(3),np.arange(3)+1,np.ones_like(pair),pair,d)
    assert z['equal_cost']==z['cost'] and z['gain_both']<0


def test_future():
    data=pd.DataFrame(dict(date=pd.date_range('2014-11-01',periods=121),rv=np.arange(121)/1.e8))
    s=data.date.to_numpy('datetime64[D]')[[109]]
    changed=data.copy()
    changed.loc[109:,'rv']=0
    prev=history()
    def apply(panel):
        raw=r.g.observe(panel,s,False)
        return list(r.issue(prev,prev,'R',np.tile(raw,(1,17,1))))
    for b in (changed,data.iloc[:109]):
        for left,right in zip(apply(data),apply(b)):
            np.testing.assert_array_equal(left[1],right[1])


def test_missing():
    raw=np.tile(history()[3][0],(3,17,1))
    raw[0,0]=-1
    raw[1,:,5]=1
    stream={rule:d for rule,p,d,k in r.issue(history(),history(),'O',raw)}
    assert not stream['WT'][1].any() and stream['DT'][1].all()
    assert all(v[0,0]==0 for v in stream.values())
