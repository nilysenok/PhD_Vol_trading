import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    alive = {j for j in actual&old&p.base if d['hour_k'][i-1,8,j]}
    began = s.setdefault('entry',{})
    done = s.setdefault('orders',{})
    lost = s.setdefault('lost',{})
    for j in range(17):
        if 1 in fills[-9:,j]:
            bar = max(u for u in range(9) if fills[u-9,j]==1)
            began[j] = (i-1,np.round(d['hour_o'][i-1,bar,j],12),p.prev-{j})
            done.pop(j,None)
            lost[j] = set()
    if key in 'AD':
        deny = s.setdefault('suspended',set())
        if p.meeting:
            deny.clear()
        for j in alive:
            peers = began[j][2]
            if len(peers)!=2:
                continue
            just = peers-p.base-lost[j]
            lost[j].update(just)
            if lost[j]==peers:
                deny.add(j)
            elif just and p.base-p.prev and j not in done:
                done[j] = i
                if key=='A':
                    why[j] = 1
                else:
                    deny.add(j)
        why[list(deny)] = 4
        if p.meeting or p.base-deny!=old:
            return p.base-deny
        return
    weak,former = None,None
    if len(p.base)==len(p.prev)==3 and len(p.base&p.prev)==2:
        weak = next((j for j in reversed(p.first) if j in alive),None)
    prev = [j for j in sorted(p.prev) if d['fresh'][i-2,j]
            and math.isfinite(d['hh'][i-2,j]) and d['hh'][i-2,j]>0]
    best = next((j for j in p.first if j in p.base),None)
    if prev and best is not None:
        first = max(prev,key=lambda j:np.round(d['hh'][i-2,j],12))
        if first!=best and first in p.first:
            former = first
    for j in alive:
        start,op,_ = began[j]
        c = np.round(d['c'][i-1,j],12)
        is_price = key in 'BE'
        if j not in done:
            trigger = (j==weak and c<op) if is_price else j==former
            if trigger:
                why[j] = 1
                done[j] = i
        elif key in 'BC' and done[j] and d['fresh'][i-1,j]:
            day = done[j]
            if not math.isfinite(d['hour_o'][day,d['lag'][1]-1,j]):
                continue
            values = [op]
            if not is_price:
                for t in range(start,day):
                    if d['fresh'][t,j]:
                        values.append(np.round(d['c'][t,j],12))
            if c>=max(values):
                why[j] = 2
                done[j] = None
    if p.meeting:
        return p.base


def size(g,x,key,lag):
    from peerSize4 import portions
    return portions(g,x,key,lag,lambda t,j:False)
