import numpy as np
from daily3 import view,pick,empty,assign


def schedule(d):
    r,m = empty(d,'ABCDEFGH')
    times = []
    leaders = []
    lock = range(0)
    timer = None
    published = {}
    pending = False
    for i in np.where(d['row'])[0]:
        p = view(d,i)
        names = pick(p)
        start = not d['row'][i-1]
        new = set(r) if start else set()
        if p.lead is not None and leaders[-1:]!=[p.lead]:
            times.append(i)
            leaders.append(p.lead)
            new.add('H')
            if len(times)<3:
                new.add('G')
            if not start:
                if i not in lock:
                    new.add('A')
                    if len(times)>=2:
                        lock = range(i,2*i-times[-2])
                if m['H'][:i].sum()%2==0:
                    new.add('B')
                pending = True
        if timer==i:
            new.add('G')
        if 'G' in new and len(times)>1:
            timer = i+times[-1]-times[-2]
        if pending and names&p.active-set(np.flatnonzero(r['C'][i-1])):
            new.add('C')
            pending = False
        for k in r:
            assign(i,r,m,k,published.get(k,names),k in new or k in published)
        published = {v:names for k,v in zip('ABC','DEF') if k in new and not start}
    return r,m
