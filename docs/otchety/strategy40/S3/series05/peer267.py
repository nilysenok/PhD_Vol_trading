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
    if key=='F' or len(old)<3 or s.get('stop'):
        return
    if 'pair' in s:
        x,y = s['pair']
        if key=='A' and p.lead is not None:
            why[x] = 6
            s['stop'] = 1
            return
        if key!='E':
            for t,flow in enumerate(fills[-9:,x]):
                if flow==1 and 'open' not in s:
                    s['open'] = d['hour_o'][i-1,t,x]
                    why[x] = 3
                if flow==-1 and 'open' in s and key!='I' and 'closed' not in s:
                    why[x] = 4
                    s['closed'] = d['hour_o'][i-1,t,x]
            if 'open' not in s or (key!='I' and 'closed' not in s):
                return
            if key in ('A','G'):
                s['stop'] = 1
                why[y] = 5
                return old-{x}|{y}
            if key=='C' and not math.log(s['closed']/s['open'])>.001:
                why[x] = 8
                s['stop'] = 1
                return
    pool = (pick(p)&p.active)-p.base-old-actual
    other = old&p.base&set(p.first[3:])
    if not pool or not other:
        return
    j,k = min(pool,key=p.first.index),max(other,key=p.first.index)
    if not p.x[j]>p.x[k]:
        return
    if 'pair' in s:
        if key in ('J','C') and not d['c'][i-1,j]>s['price'].get(j,np.inf):
            why[j] = 9
            return
        s['stop'] = 1
        why[j] = 7
    else:
        s.update(pair=(j,k),stop=key=='D',price={v:d['c'][i-1,v] for v in range(len(p.x))
                                                 if d['fresh'][i-1,v]})
        why[j] = 1
    why[k] = 2
    return old-{k}|{j}
