import pytest
from peer606.weights import by_stratum
from peer606.invariants import Compare

K = ('E_B','E_BZ','R2')


def example():
    s = {}
    def add(t,b,side,n,w,val):
        s[(*K,side,t,b)] = dict(n=n,weight=w,mean=val,contribution=w*val/4)
    add('a',1,'left',1,1,7)
    add('a',1,'right',2,1,-1)
    add('a',2,'right',1,0,9)
    add('b',1,'left',4,3,1)
    add('b',1,'right',3,3,2)
    counts = {'a':(1,None),'b':(3,None)}
    r = {side:dict(before=dict(buys=b),kept=dict(buys=k),weighted=dict(net=x))
         for side,b,k,x in [('left',5,5,2.5),('right',6,5,1.25)]}
    return s,counts,r


def test_partition():
    s,counts,r = example()
    assert by_stratum(s,counts,K,r,4,Compare())==2


@pytest.mark.parametrize('bad',['n','weight','contribution','mean','ticker','drops'])
def test_bad_partition(bad):
    s,counts,r = example()
    if bad=='drops':
        r['right']['kept']['buys']=6
    elif bad=='ticker':
        counts.update(a=(2,None),b=(2,None))
    else:
        s[(*K,'left','b',1)][bad]+=1
    with pytest.raises(ValueError):
        by_stratum(s,counts,K,r,4,Compare())


def test_no_counterpart():
    s = {(*K,'left','a',0):dict(n=1,weight=0,mean=3,contribution='')}
    r = {side:dict(before=dict(buys=n),kept=dict(buys=0),weighted=dict(net=''))
         for side,n in [('left',1),('right',0)]}
    assert by_stratum(s,{'a':(0,None)},K,r,0,Compare())==0
