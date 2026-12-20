import math
import numpy as np
from daily3 import pick

LIVE = 'BCF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if key=='E':
        if p.meeting:
            return p.base
    elif key in ('A','D'):
        before = s.get('order')
        s.clear()
        if p.meeting:
            s['order'] = (p.lead,p.base.copy())
        if before:
            leader,team = before
            if key=='D' or leader==p.lead:
                why[leader] = 1
                return team
            why[leader] = 2
    elif key=='B':
        for j in list(s):
            for u in range(9):
                if s[j]==fills[u-9,j] or (s[j]==1 and not d['hour_k'][i-1,u,j]):
                    del s[j]
                    break
        if p.meeting:
            proposed = p.base.copy()
            if s:
                proposed &= old
                for j in list(s):
                    why[j] = 4 if s[j]==1 else 3
                    if s[j]==1 and j not in proposed:
                        del s[j]
            for j in (old-proposed)&actual:
                s[j] = -1
            for j in (proposed-old-actual)&p.active:
                s[j] = 1
            return proposed
    elif p.meeting:
        s.clear()
        pair = zip(sorted((old-p.base)&actual),sorted(p.base-old-actual))
        for j,y in pair:
            s[y] = (j,len(fills))
            why[y] = 5
        return p.base-set(s)
    else:
        passed = set()
        for y,(j,start) in s.items():
            sold = np.flatnonzero(fills[start:,j]<0)
            if not len(sold):
                continue
            def step(x):
                return np.round(d['c'][i-1,x]/d['c'][i-2,x],12)
            if key=='C':
                if (start+sold[0])//9>=i-1:
                    continue
                if not all(d['fresh'][i-2:i,y]) or not all(d['fresh'][i-2:i,j]) or step(y)<=step(j):
                    continue
            passed.add(y)
        if passed:
            for j in passed:
                why[j] = 6
                del s[j]
            return old|passed
