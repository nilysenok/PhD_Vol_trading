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
    from daily3 import view
    def high(name):
        if name not in p.first:
            return False
        last = np.flatnonzero(d['fresh'][:i-1,name])
        if len(last)<126:
            return False
        return max(d['c'][last[-126:],name])<d['c'][i-1,name]
    def room():
        return set(([x for x in p.first if x in old]+sorted(old-set(p.first)))[:2])
    if 'end' in s:
        return
    if 'who' not in s:
        prev = view(d,i-1)
        for j in p.first[:3]:
            if j in old or j not in p.passed:
                continue
            if key in 'ADG':
                if not p.pace or j not in prev.first[3:]:
                    continue
                s['y'] = p.pace[0]
            elif key in 'BEI':
                k = d['hour_k'][i-2,8,j]
                up = False
                for z in d['hour_k'][i-1,:,j]:
                    up |= z and not k
                    k = z
                if not (up and k):
                    continue
            elif not high(j):
                continue
            s['who'] = j
            if key in 'DEF':
                s['end'] = True
            if key in 'CDEF':
                why[j] = 2
                return room()|{j}
            why[j] = 1
            return None if key in 'GI' else room()
        return
    j = s['who']
    if key=='C':
        if 1 in fills[-9:,j]:
            why[j],s['end'] = 5,True
        elif not high(j):
            why[j],s['end'] = 4,True
            return old-{j}
        return
    if key=='J':
        ok = high(j)
        go = True
    else:
        ok = j in pick(p)
        if key in 'BI':
            ok = ok and all(d['hour_k'][i-1,:,j])
            go = d['c'][i-2,j]<d['c'][i-1,j]
        else:
            go = len(p.pace)>0 and p.pace[0]!=s['y']
    if not ok:
        why[j],s['end'] = 4,True
    elif go:
        why[j],s['end'] = 3,True
        return (room() if key in 'GI' else old)|{j}
