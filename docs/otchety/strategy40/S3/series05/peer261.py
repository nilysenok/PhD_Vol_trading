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
    first = s.setdefault('seniority',{})
    for j in old:
        first.setdefault(j,i-1)
    if p.meeting:
        s['stop'] = False
        return p.base
    if key=='E' or s.get('stop'):
        return
    u = pick(p)
    buyers = (u-old-actual)&p.active
    sellers = ((old-u)&actual&p.active)&set(p.first)
    if not buyers or not sellers:
        return
    j,k = min(buyers,key=p.first.index),max(sellers,key=p.first.index)
    prev = view(d,i-1)
    if p.x[j]<=p.x[k] or not {j,k}.issubset(prev.first) or prev.x[j]>prev.x[k]:
        return
    mark = 2
    if key!='D':
        begin = next(t for t in range(i*9-1,-1,-1) if fills[t,k]==1)
        def pair(t,name):
            return d[name][t//9,t%9,[j,k]]
        anchor = None
        if key in ('J','C'):
            for t in range(begin,i*9):
                if not all(pair(t,'hour_k')):
                    anchor = None
                elif anchor is None and all(np.isfinite(pair(t,'hour_c'))):
                    anchor = pair(t,'hour_c')
                    if key=='C':
                        break
        else:
            anchor = pair(begin,'hour_c' if key=='G' else 'hour_o')
        if anchor is None or any(not math.isfinite(x) for x in anchor):
            why[j] = 6
            return
        growth = [np.round(d['c'][i-1,v]/price,12) for v,price in zip([j,k],anchor)]
        ahead = growth[0]>growth[1]
        up = growth[0]>1.
        if key in ('B','I') and growth[0]==growth[1]:
            winner = min((j,k),key=lambda v:(first.get(v,i),v))
            if key=='I' or winner!=j:
                why[j] = 4
                return
            mark = 5
        else:
            ok = dict(A=up and ahead,B=ahead,C=ahead,F=up,G=up and ahead,I=ahead,J=ahead)
            if not ok[key]:
                why[j] = 1
                return
    s['stop'] = True
    why[j],why[k] = mark,3
    return old-{k}|{j}
