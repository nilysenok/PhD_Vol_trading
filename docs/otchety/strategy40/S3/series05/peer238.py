import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.meeting:
        return p.base
    def walk(who):
        history = []
        for t in reversed(range(i)):
            x = d['hh'][t].round(12)
            order = sorted([k for k in range(17) if d['fresh'][t,k] and
                            math.isfinite(x[k]) and x[k]>0],key=lambda k:-x[k])
            if who not in order:
                return
            rank = order.index(who)+1
            if t==i-2 and rank<=3:
                return
            history.insert(0,(rank,order,{k:round(x[k]*1e12) for k in order}))
            if rank>9:
                break
        if history[0][0]<10 or len(history)<2:
            return
        if key=='D':
            return True
        if key in 'BEI':
            c = d['c'][t:i,who]
            rise = [b-a for a,b in zip(c,c[1:]) if b>a]
            if not rise:
                return
            adj = {'I':rise[-1],'E':0.,'B':max(rise)}[key]
            return (c[-1]-c[0]-adj)/c[0]>1e-12
        events = []
        for u,(prior,now) in enumerate(zip(history,history[1:]),1):
            r,left,a = prior
            v,right,b = now
            if key=='A' and v>r or key=='G' and a[who]>b[who]:
                return
            if key in 'AG':
                continue
            for other in set(left[:r-1])&set(right[v:]):
                if key!='F' and a[other]<=b[other]:
                    continue
                if key=='C':
                    gap = b[who]-b[other]
                    failed = False
                    for _,_,after in history[u+1:]:
                        if other not in after or after[who]-after[other]<gap:
                            failed = True
                            break
                        gap = after[who]-after[other]
                    if failed:
                        continue
                if any(day!=u and prev!=other for day,prev in events):
                    return True
                events.append((u,other))
        return key in 'AG'
    for j in pick(p)-old:
        if walk(j):
            why[j] = 1
    if why.any():
        return pick(p)
