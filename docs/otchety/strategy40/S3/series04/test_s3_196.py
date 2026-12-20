import numpy as np
from gate4 import check,market,compare,data


def test_future():
    check(196,market(),cuts=(12,28,63))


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
    return compare(196,d,data(d),(r,m),k,lag)


def test_cohort_known_yesterday():
    events=[(12,[0,1,2]),(14,[1,2,3]),(15,[1,2,4])]
    d=uniform()
    d['hour_c'][14,8,:5]=[102,105,106,108,90]
    for k in 'AC':
        assert example(d,k,events)['reasons'][15,0]==5
    assert example(d,'E',events)['team'][15,0]
    d['hour_c'][14,8,3]=np.nan
    assert example(d,'C',events)['team'][15,0]


def test_book_condition():
    events=[(12,[0,1]),(14,[1,2])]
    d=uniform()
    d['hour_c'][14,8,0]=110
    d['hour_c'][15,8,0]=95
    assert example(d,'F',events)['reasons'][16,0]==5
    assert example(d,'B',events)['team'][16,0]
    d['hour_c'][15,8,1]=150
    assert example(d,'B',events)['reasons'][16,0]==5


def test_money_time():
    from rules196 import gross
    from peer196 import contribution
    d=uniform()
    held=np.zeros((14*9,17),bool)
    held[-5:-1,0]=True
    d['hour_o'][13,4,0]=125
    d['hour_o'][13,8,0]=150
    expect=np.log(150/125)
    assert np.isclose(gross(d,14,held)[0],expect)
    assert np.isclose(contribution(d,14,held,0)/1e12,expect)
