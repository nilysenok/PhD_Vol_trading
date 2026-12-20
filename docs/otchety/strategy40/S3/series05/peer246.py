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
        s.clear()
        prior = p.prev
        team = set(p.base)
        left = prior-team
        z = prior&team
        if len(z)!=1 or len(left)!=2 or len(team)!=3:
            return team
        ongoing, = z
        out = sorted(team-z,key=p.first.index)
        for j in out:
            why[j] = 1
        if key in 'BIF':
            hist = {}
            for j in sorted(left):
                times = np.where(fills[:,j]==1)[0]
                hist[j] = int(times.max()) if len(times) else None
            ordered = sorted(hist,key=lambda j:(hist[j] is None,
                         (1 if key=='I' else -1)*(hist[j] or 0)))
            for j,w in zip(out,ordered):
                if w in actual:
                    s[j] = left if key=='F' else {w}
                    team.remove(j)
                    why[j] = 2
            return team
        def activation(name):
            line = d['hour_k'][:i,:,name].reshape(-1)
            if not line[-1]:
                return
            edges = np.where(line[1:]&~line[:-1])[0]
            if not len(edges):
                return
            for t in reversed(range(i-1)):
                values = d['hh'][t].round(12)
                seq = sorted([k for k in range(17) if values[k]>0 and math.isfinite(values[k])
                              and d['fresh'][t,k]],key=lambda k:-values[k])
                if name not in seq:
                    return
                if seq.index(name)>2:
                    return t+1,edges[-1]+1
        if key in 'CJ':
            first,second = map(activation,out)
            if first and second:
                lo,hi = sorted([first[0],second[0]])
                a,b = first[1],second[1]
                if lo*9<=min(a,b) and max(a,b)<(hi+1)*9 and (key=='J' or a!=b):
                    return team
        team.remove(out[1])
        why[out[1]] = 2
        if key!='D':
            s[out[1]] = {ongoing}
        return team
    team = set(old)
    for j,group in list(s.items()):
        for hour in range(9):
            sold = set(np.where(fills[len(fills)-9+hour]==-1)[0])&group
            if not sold:
                continue
            if key in 'AG':
                k, = sold
                end = d['hour_o'][i-1,hour,k]
                t = next(v for v in range((i-1)*9+hour-1,-1,-1) if fills[v,k]==1)
                start = d['hour_o'][t//9,t%9,k]
                if round(math.log(end/start)-(.001 if key=='A' else 0),12)<=0:
                    why[j] = 4
                    continue
            team.add(j)
            del s[j]
            why[j] = 3
            break
    if old!=team:
        return team
