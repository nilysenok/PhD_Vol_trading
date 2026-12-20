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
    u = pick(p)
    for j in list(s):
        if j not in u-old:
            del s[j]
    prev = view(d,i-1)
    allow = False
    for j in u-old:
        c = d['c'][i-1,j]
        if j in s:
            if c<s[j] and key!='I':
                why[j] = 3
            else:
                why[j],allow = 2,True
            continue
        if j not in prev.first:
            continue
        idx = np.flatnonzero(d['fresh'][:i-1,j])
        if len(idx)<126:
            continue
        v = d['c'][idx[-126:],j]
        high = max(v)
        new = max(c,max(v[1:]))
        up = prev.x[j]<p.x[j]
        got = False
        if key in 'FCJ' and c>high:
            history = [view(d,i-t) for t in range(1,{'F':0,'C':5,'J':1}[key]+1)]
            got = all(j in day.first[3:] for day in history)
        if up:
            if key in 'AGD':
                got = key=='D' or (v[-1]<c and (key=='G' or high==new))
            elif new<high:
                if key=='E':
                    got = True
                if key in 'BI':
                    s[j],why[j] = v[-1],4
        if got:
            why[j],allow = 1,True
    if allow:
        s.clear()
        return u
