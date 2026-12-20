"""Calendars with conventional selection. Source iterators produce yesterday's views only."""
from daily3 import frame,take,view,pick,empty,assign
import numpy as np


def drive(d,events):
    r,m = empty(d,'ABCHDE')
    old = prior = None
    def history():
        nonlocal old,prior
        for i in np.flatnonzero(d['row']):
            p = frame(d,i)
            p.close = d['c'][i-1]
            p.fresh = d['fresh'][i-1]
            p.day = i
            m['D'][i] = p.lead is not None
            if p.lead is not None and old!=p.lead:
                m['H'][i] = True
                old = p.lead
            if len(p.price) and prior!=p.price[0]:
                m['E'][i] = True
                prior = p.price[0]
            yield p
    count = 0
    for p,flags in events(history()):
        i = p.day
        assert d['row'][i] and i==np.flatnonzero(d['row'])[0]+count and len(flags)==3
        count += 1
        for k,v in zip('ABC',flags):
            m[k][i] = v
        new = take(p)
        for k in r:
            m[k][i] |= not d['row'][i-1]
            r[k][i] = new if m[k][i] else r[k][i-1]
    assert count==d['row'].sum()
    return r,m


def check(d,step):
    rights,events = empty(d,'ABCDEH')
    prior = {}
    memory = {}
    for i in np.where(d['row'])[0]:
        p = view(d,i)
        p.close = d['c'][i-1]
        p.fresh = set(np.flatnonzero(d['fresh'][i-1]))
        p.day = i
        moves = set(step(p,memory))
        if p.lead is not None:
            moves.add('D')
        for k,j in (('E',p.price[0] if p.price else None),('H',p.lead)):
            if j is not None and prior.get(k)!=j:
                moves.add(k)
                prior[k] = j
        target = pick(p)
        for key in rights:
            assign(i,rights,events,key,target,key in moves or not d['row'][i-1])
    return rights,events
