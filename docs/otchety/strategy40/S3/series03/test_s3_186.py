import numpy as np
from livecheck3 import check,market,compare,data
import live3
import record186
import pytest


@pytest.fixture(autouse=True)
def wire(monkeypatch):
    monkeypatch.setattr(live3,'run_first',record186.run_first)
    monkeypatch.setattr(live3,'run_second',record186.run_second)


def test_future():
    d=market()
    d['previous'] = np.zeros_like(d['hh'],int)
    check(186,d,cuts=(12,28,63))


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
    return compare(186,d,data(d),(r,m),k,lag)


def test_block():
    d=uniform()
    events = [(12,[0]),(16,[1]),(17,[2]),(18,[3])]
    d['hour_c'][16,-1,1] = 100.15
    a = example(d,'A',events)
    assert a['reasons'][17,0]==5 and a['team'][17,1]
    assert example(d,'D',events)['team'][17,2]
    d['hour_c'][16,-1,1] = 99
    c = example(d,'C',events)
    d['previous'] = c['reasons']
    assert c['reasons'][17,0]==3
    assert example(d,'F',events)['reasons'][18,0]==4


def test_order():
    d=uniform()
    events=[(12,[0]),(13,[1]),(16,[0])]
    d['hour_c'][12,2:,0] = d['hour_o'][12,2:,0] = np.nan
    assert example(d,'B',events)['team'][16,1]
    assert example(d,'E',events)['team'][16,0]
    d['hour_k'][14,2,0]=False
    assert example(d,'B',events)['team'][16,0]


def test_income():
    from rules186 import day
    from peer186 import prior
    import money
    d=uniform()
    d['hour_div'][16,0,1]=1.
    d['hour_o'][15,-1,1] = d['hour_c'][15,-1,1] = np.nan
    sim=example(d,'C',[(12,[1]),(16,[2])])
    q = sim['held'][:17*9]
    x = sim['fills'][:17*9]
    values = money.account({k:v[:17*9] for k,v in data(d).items()},q.astype(float))
    for fn in (day,prior):
        earned,charge = fn(d,q,x)
        assert np.isclose(charge,values['C'][-1].sum()*3/17)
        assert np.isclose(earned,values['G'][-1].sum()*3/17-charge)


def test_feed():
    d=uniform()
    events = [(12,[0]),(16,[1]),(17,[2]),(18,[3])]
    g=data(d)
    d['hour_div'][16,0,0]=100.
    g['known']=np.zeros_like(g['div'])
    r,m=np.zeros_like(d['k']),np.zeros(len(d['row']),bool)
    for t,names in events:
        m[t]=True
        r[t:]=False
        r[t:,list(names)]=True
    f=record186.Feed()
    c=f(186,d,g,(r,m),'C',(1,1))
    control=f(186,d,g,(r,m),'F',(1,1))
    assert c['reasons'][17,0]==3 and control['reasons'][18,0]==4
    assert g['div'][16*9,0]==100.
    g['known'][16*9,0]=100.
    assert not f(186,d,g,(r,m),'C',(1,1))['reasons'][17,0]
