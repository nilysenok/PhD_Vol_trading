import math
import numpy as np
from daily3 import pick
from daily3 import view

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.meeting:
        s.clear()
        if key!='D':
            name = next((v for v in p.first if v in p.base-old-actual),None)
            if name is not None:
                s.update(leader=name,start=i)
                why[name] = 1
        return p.base
    if not s:
        return
    x,start = s['leader'],s['start']
    if any(v==1 for v in fills[(start*9):,x]):
        s.clear()
        why[x] = 4
        return
    if key in ('B','I') and 'candidate' not in s and 'end' not in s:
        prior = view(d,i-1)
        pool = sorted((set(prior.first)&prior.passed)-old)
        options = ((w,j) for w in range(9) for j in pool if d['hour_k'][i-1,w,j]
                   and np.isfinite(d['hour_c'][i-1,w,j]))
        found = next(options,None)
        if found:
            hour,j = found
            s.update(candidate=j,when=(i-1)*9+hour)
            why[j] = 5
    if 'end' not in s:
        if x in pick(p):
            return
        s['end'] = i
        why[x] = 2
    if key=='F' and i==s['end']:
        return
    pool = [j for j in p.first if j in (p.active&p.passed)-old]
    target = None
    if key in ('E','F'):
        target = next(iter(pool),None)
    elif key in ('G','A'):
        before,then = view(d,start-1),view(d,start)
        if x in before.first:
            for j in before.first:
                if j in set(then.first)&then.active&then.passed-old:
                    if before.x[x]<before.x[j] and then.x[x]>then.x[j]:
                        if j in pool and (key=='G' or all(d['hour_k'][start:i,:,j].flat)):
                            target = j
                        break
    elif key in ('B','I'):
        if 'candidate' in s:
            j = s['candidate']
            if key=='B':
                obs = [d['hour_c'][u//9,u%9,j] for u in range(s['when'],9*i)
                       if math.isfinite(d['hour_c'][u//9,u%9,j])]
                if not any(prev>obs[0]>=curr for prev,curr in zip(obs,obs[1:])):
                    return
            if j in pool:
                target = j
    else:
        for j in pool:
            last = 0.
            for day in (range(start,i+1) if key=='C' else (start,i)):
                value = np.round(d['hh'][day-1,j],12)
                if not (math.isfinite(value) and value>last and d['fresh'][day-1,j]):
                    break
                last = value
            else:
                target = j
                break
    s.clear()
    if target is not None:
        why[target] = 3
        return (old-{x})|{target}
