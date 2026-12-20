import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    from daily3 import view
    if p.meeting:
        s.clear()
        result = set(p.base)
        newcomers = result-old
        if p.lead is None:
            return result
        if key in 'ADG':
            for t in range(i-1,np.flatnonzero(d['row'])[0]-1,-1):
                if view(d,t).lead is None:
                    continue
                for j in newcomers:
                    if not d['fresh'][t-1,j] or j not in p.first:
                        continue
                    prices = [v for v,b in zip(d['c'][t-1:i,j],d['fresh'][t-1:i,j]) if b]
                    up = sum(q>r for r,q in zip(prices,prices[1:]))
                    down = sum(q<r for r,q in zip(prices,prices[1:]))
                    if {'A':up<=down,'D':prices[-1]<=prices[0],'G':prices[-1]<=prices[-2]}[key]:
                        result.remove(j)
                        why[j] = 1
                break
        else:
            s['origin'] = p.lead
            s['names'] = {j:(p.first.index(j)>p.first.index(p.lead),p.x[j])
                          for j in newcomers}
        return result
    if not s:
        return
    lead = s['origin']
    watch = s['names']
    for j in list(watch):
        if j in actual or 1 in fills[-9:,j]:
            del watch[j]
    if key in 'BEI':
        if key=='E' or (p.pace and lead not in (p.price[0],p.pace[0])):
            s.clear()
            if not watch:
                return
            order = p.first+sorted(set(watch)-set(p.first))
            last = max(watch,key=order.index)
            new = old-{last}
            why[last] = 2
            for j in p.first:
                if j in old or j not in p.passed or not d['hour_k'][i-1,8,j]:
                    continue
                if key=='I' or not d['hour_k'][i-2,8,j] or not all(d['hour_k'][i-1,:,j]):
                    new.add(j)
                    why[j] = 3
                    break
            return new
        return
    changed = set(old)
    for j,(below,score) in list(watch.items()):
        if j==lead:
            continue
        if key=='F':
            remove = bool(p.price) and lead!=p.price[0]
        elif j in p.first and lead in p.first:
            still = p.first.index(lead)<p.first.index(j)
            remove = below and not still and (key!='J' or score<p.x[j])
            watch[j] = still,p.x[j]
        else:
            continue
        if remove:
            changed.remove(j)
            why[j] = 4
            del watch[j]
    if old!=changed:
        return changed
