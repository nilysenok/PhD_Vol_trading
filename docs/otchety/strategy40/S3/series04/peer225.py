import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if key=='E':
        import peer190
        return peer190.review(d,p,'D',s,old,held,fills,np.zeros_like(why))
    if key in 'BF':
        links = s.setdefault('pairs',{})
        missing = set()
        for j,(b,start,back) in list(links.items()):
            if back and (j not in p.base or 1 in fills[-9:,j]):
                links.pop(j)
                continue
            first = next((t for t in range(start,i) if 1 in fills[t*9:t*9+9,b]),None)
            if first is None and (b not in p.base or j in p.base):
                del links[j]
                continue
            if j not in p.base:
                why[j] = 6 if first is None else 5
                continue
            if -1 not in fills[start*9:,j]:
                del links[j]
                continue
            links[j] = b,start,True
            found = False
            for t in range(first+1,i):
                previous,current = t-1,t
                if not all(d['fresh'][u,k] and math.isfinite(d['hh'][u,k]) and d['hh'][u,k]>0
                           for u in (previous,current) for k in (j,b)):
                    continue
                delta = [np.round(d['hh'][u,j],12)-np.round(d['hh'][u,b],12)
                         for u in (previous,current)]
                if delta[0]<=0<delta[1]:
                    found = True
                    break
            if key=='B' and found:
                why[j] = 3
            else:
                missing.add(j)
                why[j] = 4
        a,b = p.prev-p.base,p.base-p.prev
        if len(a)==len(b)==1 and a&actual:
            j = next(iter(a))
            links[j] = next(iter(b)),i,False
            why[j] = 6
        if p.meeting or p.base-missing!=old:
            return p.base-missing
        return
    live = {j for j in old&actual if d['hour_k'][i-1,8,j]}
    former = old-p.base
    before = s.setdefault('purchased',set())
    before.update(j for j in p.prev if 1 in fills[-9:,j])
    before.intersection_update(p.base&p.prev)
    if key=='C' and (old&actual)-p.prev:
        why[list(before)] = 3
    kept = set()
    reduced = s.setdefault('seen',set())
    for j in live&former:
        if j in p.prev:
            start = next(t for t in range(i*9-1,-1,-1) if fills[t,j]==1)
            px = np.round(d['hour_o'][start//9,start%9,j],12)
            if not d['fresh'][i-1,j] or np.round(d['c'][i-1,j],12)<=px:
                continue
            if key=='A' and (start,j) not in reduced:
                why[j] = 1
                reduced.add((start,j))
        kept.add(j)
        if not why[j]:
            why[j] = 5
    if p.meeting or former-kept:
        kept |= p.base&live
        for j in p.first+sorted(p.base-set(p.first)):
            if j in p.base and len(kept)<3:
                kept.add(j)
        return kept
    if former:
        return kept|(old&p.base)


def size(g,x,key,lag):
    from peerSize4 import portions
    def small(t,j):
        if x['reasons'][t//9,j]!=3:
            return False
        return key=='C' or 1 not in x['fills'][9*(t//9):t,j]
    return portions(g,x,key,lag,small)
