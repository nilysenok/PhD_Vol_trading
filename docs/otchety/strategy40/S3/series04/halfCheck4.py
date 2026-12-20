"""Replay both queues and independent weighted books on synthetic sessions only."""
import numpy as np
from flow4 import flow3
import fraction4,gate4,livecheck3 as l,money
from auditHalf4 import amounts

LAGS = ((1,1),(2,1),(1,2),(2,2))


def run(n,d,core,key,lag):
    g = l.data(d)
    m = gate4.compare(n,dict(d,lag=lag),g,core,key,lag)
    rights = m['team'].repeat(9,axis=0)
    with gate4.restrict(~core[0].repeat(9,axis=0)):
        for actor in (l.author70,l.peer70):
            x = actor.execute(g['o'],g['k'],rights,l.dated148.clock(rights),*lag)
            for k,v in x.items():
                np.testing.assert_array_equal(m[k],v)
    m.update(rights=rights)
    m.update(fraction4.scale(n,dict(g,right=rights),m,key,lag))
    u,v = (fn(g,m['weight']) for fn in (money.account,money.alternative))
    for k in u:
        np.testing.assert_allclose(u[k],v[k],atol=1e-12,rtol=0)
    trades,detail = money.ledger(g,m['weight'],m)
    assert abs(detail['total_pp']-(u['G']-u['C']).sum()*100/17)<1e-8
    detail['max_slots'] = int(m['held'].sum(1).max())
    fields = {k:np.pad(v,((144,0),(0,0))) for k,v in u.items()}
    for k in ('orders','rebalance','weight','held','fills','topups','reductions','rights'):
        fields[k] = np.pad(m[k],((144*9,0),(0,0)))
    fields['episodes'] = trades
    label = ('main','entry','exit','both')[LAGS.index(lag)]
    valid = np.pad(np.isfinite(g['o']),((144*9,0),(0,0)))
    amounts({label+'_'+k:v for k,v in fields.items()},label,key,detail,valid)
    return m


def check(n):
    d = l.market()
    r,m = l.dated148.schedule(148,d)
    core = r['C'],m['C']
    t = 61
    clip = {k:v[:t+1].copy() for k,v in d.items()}
    for k in ('hour_c','hour_o','c','hh'):
        clip[k][t] = np.nan
    clip['hour_k'][t] = clip['hour_k'][t-1,8]
    clip['fresh'][t] = clip['passed'][t] = False
    clip['k'][t] = False
    cr,cm = l.dated148.schedule(148,clip)
    part = cr['C'],cm['C']
    for u,v in zip(core,part):
        np.testing.assert_array_equal(u[:t+1],v)
    for key in 'ABCDEF':
        for lag in LAGS if key in 'ABC' else ((1,1),):
            sim = run(n,d,core,key,lag)
            short = run(n,clip,part,key,lag)
            for k in ('team','event','reasons'):
                np.testing.assert_array_equal(sim[k][:t+1],short[k])
            np.testing.assert_equal(sim['weight'][:9*t],short['weight'][:9*t])


def uniform():
    d = l.market()
    d['hour_k'][:] = d['k'][:] = d['fresh'][:] = d['passed'][:] = True
    d['hour_o'][:] = d['hour_c'][:] = d['c'][:] = 100
    d['hh'][:] = np.linspace(.90,.20,17)
    return d


def example(n,d,k,events,lag=(1,1)):
    r,m = np.zeros_like(d['k']),np.zeros(len(d['row']),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return run(n,d,(r,m),k,lag)
