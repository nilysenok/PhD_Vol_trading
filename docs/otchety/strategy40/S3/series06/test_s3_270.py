import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(270,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(270,d,data(d),(r,m),k,lag)


ev = [(12,[0,1,2])]


def close(d,i,x):
    d['hour_c'][i,-1,0] = d['c'][i,0] = x


def test_loss():
    d=uniform()
    close(d,12,99)
    close(d,14,101)
    close(d,15,99)
    for lag in ((1,1),(1,2),(2,1),(2,2)):
        a=example(d,'A',ev,lag)
        assert np.array_equal(a['reasons'][13:16,0],[1,2,3])
        assert a['fills'][9*15+1+lag[0],0]==1
        assert (a['reasons'][:,0]==1).sum()==1
        assert example(d,'D',ev,lag)['reasons'][14,0]==3
        assert not example(d,'G',ev,lag)['team'][13:,0].any()


def test_gap():
    d=uniform()
    d['hour_o'][13,0,0]=98
    a=example(d,'B',ev)
    assert a['reasons'][14,0]==1 and a['reasons'][15,0]==3
    d['hour_o'][13,0,0]=100
    assert not example(d,'B',ev)['reasons'].any()


def test_peak():
    d=uniform()
    d['hour_c'][12,1,0]=110
    assert not example(d,'C',ev)['reasons'].any()
    d['hour_c'][12,3,0]=101
    close(d,13,101)
    close(d,14,102)
    a=example(d,'C',ev)
    assert np.array_equal(a['reasons'][13:16,0],[1,2,3])


def test_cancel():
    d=uniform()
    close(d,12,99)
    assert example(d,'A',ev+[(14,[1])])['reasons'][14,0]==4
    d['hour_k'][13,2,0]=False
    a=example(d,'G',ev)
    assert a['reasons'][14,0]==4 and a['team'][14,0]


def test_counts():
    from cycles6 import cycles
    d=uniform()
    close(d,12,99)
    close(d,14,101)
    for tag,lag in [('main',(1,1)),('entry',(2,1)),('both',(2,2)),('exit',(1,2))]:
        a=example(d,'A',ev,lag)
        h=example(d,'B',ev,lag)
        def pack(obj):
            return dict(state=data(d)['k'],rights=obj['team'].repeat(9,axis=0),
                        **{tag+'_'+key:item for key,item in dict(obj,rights=obj['team'].repeat(9,axis=0),
                            G=np.zeros_like(d['c']),C=np.zeros_like(d['c'])).items()})
        assert cycles(pack(a),pack(h),tag)[:7]==[1,1,1,1,0,0,2]
