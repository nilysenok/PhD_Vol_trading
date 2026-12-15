import numpy as np
import pandas as pd
import pytest
from fractions import Fraction
from models_v2.gl3v.gibrid import queue742 as g,queue750 as z


def test_ties():
    assert not z.Rank([5],[2]).above(22,1)
    assert z.Rank([7],[2]).above(33,1)
    big=10**33
    assert z.Rank([5*big+1],[2*big]).above(22,1)
    assert not z.Rank([7*big-1],[2*big]).above(33,1)


def test_swapped():
    a,old=z.masks([3,2],[44,11],[17,17])
    assert old==2
    assert a[0].above(22,1)==1 and a[1].above(22,22)==2
    assert z.count(1^2)==2
    assert z.count(a[2].above(22,17))==1


def test_market():
    raw=np.full((3,17,10),-1)
    for j in range(3):
        raw[j,:8+j,0]=1
        raw[j,:8+j,1]=np.arange(1,9+j)
    np.testing.assert_array_equal(z.market(raw),[[8,255,0],[9,511,10],[10,1023,11]])


def test_truncated():
    df=pd.DataFrame({'date':pd.date_range('2014-12-01',periods=115),'rv':np.arange(1,116)*1.e-12})
    for j in (44,65,101):
        s=df.date.values[[j]].astype('datetime64[D]')
        a=g.observe(df,s,True)
        changed=df.copy()
        changed.loc[j:,'rv']=.1
        np.testing.assert_array_equal(a,g.observe(changed,s,True))
        np.testing.assert_array_equal(a,g.observe(df.iloc[:j],s,True))
        assert (a[0,0]<0)==(j==65)


def test_eligibility():
    x=np.array([[22,5,6,7,17],[22,4,5,6,7],[21,7,8,7,7],[22,6,7,18,8]])
    assert z.eligible(x).tolist()==[True,False,False,False]


def test_cold_and_mature():
    s=np.arange(4)
    raw=np.ones((4,10),int)
    raw[:,:2]=22
    today=np.broadcast_to(raw[:,None,:],(4,17,10))
    packet=(s,s+1,np.zeros(4,int),raw,np.full((4,2),3))
    with pytest.raises(ValueError):
        z.classify(packet,'R',today,dict.fromkeys(s,44),4)
    a=z.classify(packet,'R',today,dict.fromkeys(s,44),5)
    assert not a[:,1:].any() and not z.eligible(a,1).any()
    assert (a[:,0,:5]==4).all() and not a[:,0,5:].any()


def test_direct():
    rng=np.random.default_rng(753)
    y=list(map(int,rng.integers(1,101,44)))
    d=list(map(int,rng.integers(20,501,44)))
    for D in (22,66,103,116):
        for u in (1,D,130):
            bits=sum(1<<j for j,(q,v) in enumerate(zip(y,d)) if 22*round(Fraction(q*u,v))>2*D)
            assert z.Rank(y,d).above(D,u)==bits
