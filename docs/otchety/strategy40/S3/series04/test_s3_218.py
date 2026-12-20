import numpy as np
import flow4
from permit218 import check,compare
from livecheck3 import market,data


def test_future():
    check(218,market(),cuts=(12,28,63))


def uniform():
    d=market()
    d['hour_k'][:] = d['k'][:] = d['fresh'][:] = d['passed'][:] = True
    d['hour_o'][:] = d['hour_c'][:] = d['c'][:] = 100
    d['hh'][:] = np.linspace(.90,.20,17)
    return d


def example(d,k,events,lag=(1,1)):
    r,m = np.zeros_like(d['k']),np.zeros(len(d['row']),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(218,d,data(d),(r,m),k,lag)


def schedule(d,key,lag=(1,1)):
    d['hour_k'][15,:,0]=False
    e=[(12,[0,1,2]),(13,[1,2,3]),(14,[1,2,4]),(19,[1,2,5])]
    return example(d,key,e,lag)


def test_late():
    d=uniform()
    for lag in ((1,1),(2,2)):
        a=schedule(d,'A',lag)
        assert a['reasons'][16,3]==8 and a['fills'][9*16:9*17,3].sum()==1
        assert not a['team'][16,4]
        assert schedule(d,'E',lag)['team'][16,4]
    d['hour_c'][14,4,3]=99
    assert schedule(d,'B')['team'][16,4]
    d['hour_k'][14,:,3]=False
    assert schedule(d,'A')['team'][16,4]
    assert schedule(d,'F')['team'][16,3]


def test_break():
    d=uniform()
    d['c'][15,3:5]=110
    d['hour_c'][15,8,3:5]=110
    c=schedule(d,'C')
    assert c['reasons'][16,4]==7 and not c['team'][16,3]
    d['hour_c'][14,4,4]=110
    assert schedule(d,'C')['reasons'][16,3]==8


def test_block_next():
    d=uniform()
    d['hour_c'][16,:8,3]=d['hour_o'][16,:8,3]=np.nan
    x=schedule(d,'A')
    assert x['orders'][16*9+8,3]==1
    assert not x['team'][17,3] and x['fills'][17*9,3]==0
    d=uniform()
    d['hour_k'][17,1:6,3]=False
    x=schedule(d,'A')
    assert not (x['fills'][17*9:19*9,3]>0).any()


def test_pause_sale():
    d=uniform()
    d['hour_k'][14,8,0]=False
    d['hour_c'][15,:,0]=d['hour_o'][15,:,0]=np.nan
    x=schedule(d,'A')
    assert x['team'][16,0] and x['fills'][9*16,0]==-1
    assert x['reasons'][17,3]==8


def test_book_wrapper():
    from unittest.mock import patch
    from contextlib import ExitStack
    from permit218 import live3,setup
    from flow4 import s
    def verify(f,g,signal,key,lag):
        x=live3.author70.execute(g['o'],g['k'],g['right'],live3.dated148.clock(g['right']),*lag)
        return None,x,None
    d=uniform()
    d['hour_k'][15,:,0]=False
    g=data(d)
    m=np.zeros(len(d['row']),bool)
    r=np.zeros_like(d['k'])
    for t,names in [(12,[0,1,2]),(13,[1,2,3]),(14,[1,2,4])]:
        m[t]=True
        r[t:]=False
        r[t:,names]=True
    with ExitStack() as stack:
        stack.enter_context(patch.object(live3.dated148,'book',verify))
        setup(stack)
        for lag in ((1,1),(2,2)):
            sim=live3.compare(218,d,g,(r,m),'A',lag)
            g['right']=sim['team'].repeat(9,axis=0)
            _,proof,_=live3.dated148.book(None,g,None,'A',lag)
            np.testing.assert_array_equal(proof['fills'],sim['fills'])
            assert not proof['blocked'][16*9,3] and proof['blocked'][17*9,3]
