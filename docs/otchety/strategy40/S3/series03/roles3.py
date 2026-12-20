"""Two independent portfolio loops on the previous day's snapshot."""
from daily3 import frame,take,view,pick,empty,assign
import numpy as np


def drive(d,labels,process):
    r,m = empty(d,labels+'H')
    leader = None
    state = {}
    for i in np.flatnonzero(d['row']):
        p = frame(d,i)
        p.close = d['c'][i-1]
        p.fresh = d['fresh'][i-1]
        p.day = i
        p.init = not d['row'][i-1]
        p.meeting = p.init or p.lead is not None and leader!=p.lead
        if p.lead is not None:
            leader = p.lead
        p.target = take(p)
        p.previous = {k:v[i-1].copy() for k,v in r.items()}
        changes = process(p,state)
        if p.meeting:
            changes['H'] = p.target
        assert changes.keys()<=r.keys()
        if p.init:
            assert changes.keys()==r.keys()
        for k in r:
            r[k][i] = changes.get(k,r[k][i-1])
            m[k][i] = k in changes
    return r,m


def check(d,labels,logic):
    r,m = empty(d,'H'+labels)
    last = []
    memory = {}
    held = {k:set() for k in r}
    for i in np.where(d['row'])[0]:
        p = view(d,i)
        p.fresh = set(np.flatnonzero(d['fresh'][i-1]))
        p.close = d['c'][i-1]
        p.day = i
        first = not d['row'][i-1]
        now = first or p.lead is not None and last[-1:]!=[p.lead]
        if p.lead is not None:
            last.append(p.lead)
        update = logic(p,held,memory,first,now)
        if now:
            update['H'] = pick(p)
        assert not first or update.keys()==r.keys()
        for k in r:
            held[k] = set(update.get(k,held[k]))
            assign(i,r,m,k,held[k],k in update)
    return r,m


def select(p,keep,slots=3):
    left = slots-keep.sum()
    seq = p.first[~keep[p.first]][:left]
    return keep|(np.isin(np.arange(len(keep)),seq)&p.passed)


def add(p,names,limit=3):
    other = [j for j in p.first if j not in names]
    return set(names)|(set(other[:limit-len(names)])&p.passed)
