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
        return p.base
    if s.get('end'):
        return
    import itertools
    def prices(j):
        return [(v[j],w[j]) for v,w in zip(d['hour_o'][i-1],d['hour_c'][i-1])]
    def signs(j):
        return [int(b>a)-int(b<a) for a,b in prices(j)]
    starts = {}
    for j in set(p.first)&p.passed-old:
        if not all(math.isfinite(a) and math.isfinite(b) for a,b in prices(j)):
            continue
        mode = d['hour_k'][i-2,8,j]
        for u,flag in enumerate(d['hour_k'][i-1,:,j]):
            if not flag:
                starts.pop(j,None)
            elif not mode:
                starts[j] = u
            mode = flag
    line = sorted(starts,key=lambda j:(starts[j],j))
    def admit(choices,stage):
        team = set(choices)
        for j in choices:
            why[j] = stage
        if 'leader' in s:
            team.add(s['leader'])
        for j in p.first+sorted(old-set(p.first)):
            if j in old and len(team)<3:
                team.add(j)
        s['end'] = True
        return team
    if 'later' in s:
        return admit([j for j in s['later'] if all(d['hour_k'][i-1,:,j])],3)
    if 'leader' in s:
        for who in line:
            if key=='I' or signs(who)!=s['bits']:
                return admit([who],3)
        return
    if len(line)<2:
        return
    for j in line:
        why[j] = 1
    j,k = line[:2]
    if key=='A':
        def at(v,t):
            return d['hour_c'][t//9,t%9,v]
        records = []
        for left,right in itertools.combinations(line,2):
            end = (i-1)*9+min(starts[left],starts[right])
            if end<10:
                continue
            if not all(math.isfinite(at(v,t)) for v in (left,right) for t in range(end-10,end)):
                continue
            score = sum(1 for t in range(end-9,end) if at(left,t)>at(left,t-1)
                        and at(right,t)>at(right,t-1))
            records.append((score,[left,right]))
        return admit(min(records,key=lambda item:item[0])[1] if records else [j],2)
    if key in 'BI':
        out = admit([j],2)
        s.clear()
        s.update(leader=j,bits=signs(j))
        return out
    if key in 'CJ':
        def rebound(name):
            close = [c for o,c in prices(name)]
            hit = close.index(min(close)) if key=='J' else 8-close[::-1].index(min(close))
            return hit+1
        a,b = rebound(j),rebound(k)
        return admit([j,k] if a!=b and a<=8 and b<=8 else [j],2)
    if key=='F':
        s['later'] = line[:2]
        return
    return admit(line[:1 if key=='E' else 3 if key=='D' else 2],2)
