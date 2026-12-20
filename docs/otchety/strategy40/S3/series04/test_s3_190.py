import numpy as np
from gate4 import check,market,compare,data


def test_future():
    check(190,market(),cuts=(12,28,63))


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
    return compare(190,d,data(d),(r,m),k,lag)


def test_prices_and_loss():
    d=uniform()
    events=[(12,[0,1,2]),(14,[1,2,3])]
    d['c'][13:17,0]=[110,106,105,100]
    for key,last in zip('ABC',(17,15,16)):
        sim=example(d,key,events)
        assert np.all(sim['team'][14:last,0]) and not sim['team'][last,0]
        assert sim['team'][last,3] and sim['fills'][9*last,0]==-1
    assert example(d,'D',events)['team'][-1,0]
    assert not example(d,'E',events)['team'][17,3]
    d['c'][13,0]=99
    assert example(d,'B',events)['team'][14,0]
    for k in 'AC':
        assert not example(d,k,events)['team'][14,0]


def test_missing_sale_and_return():
    d=uniform()
    d['c'][:,0]=106
    events=[(12,[0,1,2]),(14,[1,2,3]),(19,[0,1,2])]
    d['hour_k'][14,1:7,0]=False
    d['hour_o'][14,3:7,0]=np.nan
    sim=example(d,'A',events)
    assert sim['fills'][14*9+7,0]==-1
    assert not (sim['orders'][14*9:19*9,0]>0).any()
    assert sim['fills'][19*9+2,0]==1
    d=uniform()
    d['fresh'][13,0]=False
    d['c'][13,0]=107
    assert not any(example(d,k,events)['team'][14,0] for k in 'ABC')
    assert example(d,'D',events)['team'][14,0]


def test_ban_until_meeting():
    d=uniform()
    events=[(12,[0,1]),(18,[0,1])]
    d['hour_k'][13,2:,0]=False
    d['k'][13,0]=False
    a,f=(example(d,k,events) for k in 'AF')
    assert a['fills'][14*9+2,0]==1
    assert not f['team'][14:18,0].any()
    assert f['fills'][18*9+2,0]==1


def test_cut_and_release():
    d=uniform()
    d['c'][13,0]=105
    d['hour_o'][15,:6,0]=np.nan
    events=[(12,[0,1,2]),(14,[1,2,3])]
    x=example(d,'A',events)
    assert x['fills'][15*9+6,0]==-1
    assert np.flatnonzero(x['fills'][:,3]==1)[0]>=15*9+6
    assert x['held'].sum(1).max()<=3


def test_sensitivity():
    import flow4
    from audit4 import bootstrap
    v=np.arange(10000,dtype=float)
    a=flow4.limits(v[::-1])
    assert [a['q'+str(j)] for j in (1,2,3,5,167)]==[0,1,2,4,166]
    m=[(np.ones(i),np.ones(i,bool)) for i in (48,36)]
    assert bootstrap(m)['q1']==1.0


def test_rejoin_pending_or_exit():
    from cycles4 import trace
    d=uniform()
    d['c'][:,0]=108
    for status,events in (('back',[(12,[0]),(14,[1]),(17,[0])]),
                          ('edge',[(12,[0]),(14,[1])]), ('sale',[(12,[0]),(14,[1])])):
        if status=='sale':
            d['c'][16:,0]=99
        sim=example(d,'A',events)
        base=np.zeros_like(d['k'])
        for i,v in events:
            base[i:]=False
            base[i:,v]=True
        t=trace(sim['team'].repeat(9,axis=0),base.repeat(9,axis=0),sim['orders'],sim['fills'],sim['held'])
        assert t==[(14,0,status)]
