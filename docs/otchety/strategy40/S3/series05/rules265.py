import numpy as np
from daily3 import take
from daily3 import frame

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if key=='D':
        return p.base if p.meeting else None
    if p.meeting:
        prev = s.copy()
        s.clear()
        r = p.base.copy()
        if 'a' in prev and r[prev['a']]:
            j,t = prev['a'],prev['start']
            buys = np.flatnonzero(fills[t*9:,j]>0)+t*9
            if 'lost' in prev:
                buys = buys[buys<prev['lost']*9]
            block = False
            if len(buys) and key in 'AGCJ':
                block = key!='C' or (fills[buys[0]+1:,j]<0).any()
                if key=='A':
                    s['from'] = buys[0]//9
            if key in 'BI' and 'lost' in prev:
                x,y = d['c'][i-1,j],d['c'][prev['lost']-1,j]
                block = not p.valid[j] or x<y or key=='B' and x==y
            trace[j] = 3 if block else 5
            if block:
                s['ban'] = j
                r[j] = False
        return r
    u = take(p)
    r = p.base.copy()
    if 'ban' in s:
        j = s['ban']
        if key=='A' and d['fresh'][i-1,j]:
            m = np.arange(s['from'],i-1)
            v = d['c'][m[d['fresh'][m,j]],j]
            if len(v) and d['c'][i-1,j]>v.max():
                del s['ban']
                trace[j] = 4
        if 'ban' in s:
            r[j] = False
    if 'a' not in s:
        possible = u&~p.base&~h&p.active
        possible[frame(d,i-1).first[:3]] = False
        pool = p.first[possible[p.first]]
        if len(pool):
            s.update(a=pool[0],start=i)
            trace[pool[0]] = 1
    if 'a' in s and 'lost' not in s:
        j = s['a']
        if key!='F' and p.valid[j] and not u[j]:
            s['lost'] = i
            trace[j] = 2
        else:
            if 'out' not in s and r.sum()==3:
                order = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
                losers = order[(r&~u)[order]]
                s['out'] = losers[-1] if len(losers) else order[r[order]][-1]
            if 'out' in s:
                r[s['out']] = False
            r[j] = True
    if not np.array_equal(old,r):
        return r
