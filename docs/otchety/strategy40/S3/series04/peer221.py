import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if key=='E':
        import peer190
        return peer190.review(d,p,'D',s,old,held,fills,np.zeros_like(why))
    if key in 'BDF':
        if p.meeting:
            return p.base
        return
    active = {j for j in actual&old if d['hour_k'][i-1,-1,j]}
    seq = [j for j in p.first if j in p.base]+sorted(p.base-set(p.first))
    gone = old-p.base
    def fill(mem):
        for j in seq:
            if len(mem)<3:
                mem.add(j)
        return mem
    if key=='C':
        hold = set()
        for j in gone&active:
            if j in p.prev:
                why[j] = 1
            elif (d['fresh'][i-1,j] and np.round(d['c'][i-2,j],12)>
                  np.round(d['c'][i-1,j],12)):
                continue
            else:
                why[j] = 4
            hold.add(j)
        if p.meeting or gone-hold:
            return fill(hold|(active&p.base))
        return (hold|(old&p.base)) if gone else None
    part = s.setdefault('partials',set())
    part.difference_update(j for j in list(part) if any(fills[-9:,j]))
    if 'former' in s:
        a,b = s['former'],s['new']
        if s.pop('began',False):
            if a in active and math.isfinite(d['hour_o'][i-1,d['lag'][-1]-1,a]):
                part.add(a)
        elif not s['used'] and 1 in fills[-9:,b]:
            s['used'] = True
            if b in actual:
                part.add(b)
        if a in gone&part&active and b in p.base:
            why[a],why[b] = 4,5 if s['used'] else 3
            return fill({a,b}|(p.base&active))
        s.pop('former')
        return p.base
    if p.meeting:
        potential = active&gone-part
        new = next((j for j in seq if j not in old and d['hour_k'][i-1,8,j]),None)
        if potential and new is not None and len(actual)<3:
            s.update(former=min(potential),new=new,began=True,used=False)
            why[min(potential)] = 1
            return old
        return p.base


def size(g,x,key,lag):
    from peerSize4 import portions
    def small(t,j):
        if key=='F':
            return True
        if key=='A':
            return x['reasons'][t//9,j]==3 and 1 not in x['fills'][9*(t//9):t,j]
        if key!='B':
            return False
        when = max(u for u in (t-lag[0],t-lag[0]-1)
                   if x['orders'][u,j]>0 and u+lag[0]+int(u%9!=8)==t)
        u = when
        while u>=0 and g['right'][u,j]:
            if g['k'][u,j] and not g['k'][u-1,j]:
                return False
            u -= 1
        return True
    return portions(g,x,key,lag,small)
