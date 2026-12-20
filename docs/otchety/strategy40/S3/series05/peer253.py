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
        return p.base
    if s.get('used') or len(old)!=3:
        return
    def exchange(j,k):
        why[j] = 3
        s['used'] = 1
        return (old-{k})|{j}
    if 'waiting' in s:
        j,k = s.pop('waiting')
        if j in pick(p) and k in p.first and p.x[j]>p.x[k]:
            trial = list(d['hour_k'][i-1,:,j])
            if trial[-1] and (not d['hour_k'][i-2,8,j] or False in trial):
                return exchange(j,k)
            s['waiting'] = j,k
            return
        why[j] = 4
    days = d['calendar']
    if key in 'ABC' and days[i-1]<days[i-2]+3:
        return
    if key in 'GIJ' and days[i-2]<days[i-3]+3:
        return
    j = next((v for v in p.first if v in pick(p)-old),None)
    if j is None or any(v not in p.first for v in old):
        return
    k = max(old,key=p.first.index)
    prev = view(d,i-1)
    if p.x[j]<=p.x[k] or not {j,k}.issubset(prev.first):
        return
    for z in (j,k):
        for series in ('hour_c','hour_o'):
            if any(not math.isfinite(x) for x in d[series][i-2:i,:,z].flat):
                return
    why[j] = 1
    if key in ('J','F','C'):
        if prev.x[k]>prev.x[j]:
            why[j] = 2
            s['waiting'] = j,k
        return
    if j not in p.active:
        return
    o,c = d['hour_o'],d['hour_c']
    if key in ('G','D','A'):
        if j in pick(prev)&pick(view(d,i-2)):
            if c[i-1,8,j]>=c[i-2,8,j] and o[i-1,0,j]<c[i-2,8,j]:
                return exchange(j,k)
    elif prev.x[k]>=prev.x[j]:
        def adjusted(v):
            return np.round(p.x[v]*c[i-2,8,v]/o[i-1,0,v],12)
        if adjusted(j)>adjusted(k):
            return exchange(j,k)
