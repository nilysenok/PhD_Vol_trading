import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if key=='D':
        return p.base if p.meeting else None
    wait=s.setdefault('records',{})
    def price(u,j):
        return round(d['hour_c'][u//9,u%9,j],12)
    def recent(last,j,n):
        values=[]
        for u in range(last,-1,-1):
            m=price(u,j)
            if math.isfinite(m):
                values.append(m)
                if len(values)==n:
                    return max(values)
        return math.inf
    if key in 'ABE':
        for j in list(wait):
            if j not in p.base:
                del wait[j]
                continue
            if key=='E':
                continue
            start=wait[j]
            current=next(u for u in range(9*i-1,start-1,-1) if math.isfinite(price(u,j)))
            if current==start:
                continue
            limit=recent(start,j,9) if key=='A' else max(price(z,j) for z in range(start,current))
            if price(current,j)>limit:
                del wait[j]
                why[j]=3
        for j in p.base-actual:
            if key!='B':
                for u in range(9*i-1,9*i-10,-1):
                    if fills[u,j]==1:
                        break
                    if p.expired[u,j]:
                        wait[j]=next(v for v in range(u-1,-1,-1) if p.orders[v,j]==1)
                        why[j]=1
                        latest=next((price(z,j) for z in range(9*i-1,u,-1) if math.isfinite(price(z,j))),None)
                        if key=='A' and latest is not None and latest>recent(wait[j],j,9):
                            del wait[j]
                            why[j]=6
                        break
            if key!='A' and p.meeting and old-p.base and j in p.pending:
                wait[j]=next(v for v in range(9*i-1,-1,-1) if p.orders[v,j]==1)
                why[j]=2
        result=p.base-set(wait)
        if p.meeting or result!=old:
            return result
        return None
    active={j for j in old&actual if d['hour_k'][i-1,8,j]}
    gone=old-p.base
    retain=active-p.base
    if p.meeting:
        wait.clear()
    else:
        for j in wait:
            if any(price(z,j)<wait[j] for z in range(9*i-9,9*i)):
                wait[j]=math.inf
    if p.meeting or gone-retain:
        result=active.copy()
        for j in p.first+sorted(p.base-set(p.first)):
            if j in p.base and len(result)<3 and wait.get(j)!=math.inf:
                result.add(j)
        for j in list(wait):
            if j in result:
                del wait[j]
                why[j]=3
            elif wait[j]==math.inf:
                why[j]=5
        if p.meeting and retain:
            for j in (p.base-result)&set(np.flatnonzero(d['hour_k'][i-1,8])):
                why[j]=4
                if key=='C':
                    wait[j]=recent(9*i-1,j,9)
        return result
    if gone:
        return old
