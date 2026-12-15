import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue752 as f,queue750 as z


def test_inverted():
    assert f.sensitivity(5,1,.25)==-1.
    assert f.sensitivity(5,5,.25)==0.
    assert 1+.75*f.sensitivity(8,1,.25)>0
    for p in (0,1):
        with pytest.raises(ValueError):
            f.sensitivity(6,4,p)


def test_same_class():
    point=f.point(f.prepare([1,4],[22,22],[44,44]),22,44,.25)
    k,ratio=point
    assert len(set(k))==1 and ratio==[1.,1.]
    assert f.point(f.prepare([0,4],[22,22],[44,44]),22,44,.25) is None


def test_relabel():
    state=f.prepare([5,2,1,6],[66,11,22,22],[44]*4)
    k,ratio=f.point(state,22,44,.5)
    assert k[0]!=k[1] and k[3]==k[1] and k[4]==k[0]
    assert k[-1]==k[1] and ratio[1]==1.


def test_order():
    loss=dict(B=4.,G=2.,V=3.,M=.5)
    c,n,i=f.decomposition(loss,'')
    assert i==.5 and c+n+i==loss['B']-loss['M']


def test_issue():
    s=np.arange(30)
    raw=np.full((30,10),22)
    history=(s,s+5,np.zeros(30,int),raw,np.where((s%3==0)[:,None],4,1))
    today=np.full((5,17,10),22)
    tape=dict.fromkeys(s,44)
    def calc(a,mid):
        keep=z.eligible(z.classify(history,'R',a,tape,36))
        prob={rule:np.full(keep.shape,mid) for rule in f.r.RULES}
        return f.issue(history,'R',a,tape,36,keep,prob,np.ones_like(keep,float))
    got,info=calc(today,.25)
    assert all((v==1.).all() for v in got.values()) and info['active']==5
    assert calc(today,0.)[1]['refused']==5
    today[2:]*=2
    for x in (today,today[:2]):
        new,_=calc(x,.25)
        for key in got:
            np.testing.assert_array_equal(new[key][:2],got[key][:2])
