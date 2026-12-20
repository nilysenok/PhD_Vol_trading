import numpy as np
import flow5
from livecheck3 import check,market,compare,data


def test_future():
    check(230,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(230,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2]),(18,[0,1,2])]


def test_before_publication():
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        d=uniform()
        d['hour_k'][:,:,2]=False
        d['hh'][14:,3]=.99
        a = example(d,'A',EVENTS,lag)
        assert a['reasons'][15,3]==1 and a['reasons'][15,2]==2
        assert a['fills'][9*15+lag[0]+1,3]==1
        assert a['fills'][9*18+lag[1]-1,3]==-1
        assert not example(d,'C',EVENTS,lag)['team'][15,3]


def test_protection():
    d=uniform()
    d['hh'][14:,3]=.99
    assert example(d,'A',EVENTS)['reasons'][15,3]==4
    x=example(d,'G',EVENTS)
    assert x['reasons'][15,2]==3 and x['fills'][15*9,2]==-1


def test_separated():
    d=uniform()
    d['hour_k'][:,:,2]=False
    d['hh'][13:,3]=.99
    d['passed'][:15,3]=False
    d['hour_k'][:16,:,3]=False
    assert example(d,'B',EVENTS)['team'][16,3]
    assert not example(d,'A',EVENTS)['team'][16,3]
    c=example(d,'C',EVENTS)
    assert c['team'][17,3] and not c['team'][16,3]


def test_cycles():
    from path5 import compare as diff
    def stub(times):
        state = np.zeros((36,17),bool)
        state[1:19,0] = state[22:,0] = True
        orders = np.zeros_like(state,int)
        fills = orders.copy()
        pairs = []
        for t,u,v in times:
            orders[t,0]=1
            q=t+1+int(t%9!=8)
            fills[q,0]=1
            pairs.append([0,q,u,v,0])
        return dict(state=state,main_orders=orders,main_fills=fills,trades=np.array(pairs))
    x=stub([(1,5,1.),(8,13,3.),(23,29,9.)])
    y=stub([(2,7,5.),(22,31,7.)])
    assert diff(x,y)==[1,-4.,0,0,1,2.,0,0,0,0,1,3.,0,0]
