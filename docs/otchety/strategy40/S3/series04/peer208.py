import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    active = {j for j in old&actual if d['hour_k'][i-1,-1,j]}
    gone = old-p.base
    fresh = gone & active & p.prev
    prior = (gone & active)-p.prev
    chosen = fresh|prior
    if key!='D':
        from decimal import Decimal
        def mark(u,j):
            return Decimal(str(round(d['hour_c'][u//9,u%9,j],12)))
        memory=s.setdefault('steps',{})
        for j in fresh:
            start=next(mark(u,j) for u in range(9*i-1,-1,-1) if mark(u,j).is_finite())
            b=next(u for u in range(9*i-1,-1,-1) if fills[u,j]==1)
            cost=Decimal(str(round(d['hour_o'][b//9,b%9,j],12)))
            memory[j]=dict(base=start,previous=start,cost=cost,level=None,amount=Decimal(0),done=False)
        for j in prior:
            m=memory[j]
            values=[mark(u,j) for u in range(9*i-9,9*i)]
            if key in 'AE':
                if not m['done'] and all(z.is_finite() for z in values):
                    m['done']=True
                    up=values.index(max(values))
                    down=values.index(min(values))
                    if (down>up if key=='A' else values[-1]<values[0]):
                        chosen.remove(j)
                continue
            for price in values:
                if not price.is_finite():
                    continue
                prev=m['previous']
                m['previous']=price
                if key=='B':
                    if m['level'] is not None and price<m['level']:
                        chosen.remove(j)
                        break
                    if prev<=m['cost']<price:
                        m['level']=price
                if key=='C':
                    credit=m['amount']+price-prev
                    if m['amount']>0 and credit<=0:
                        chosen.remove(j)
                        break
                    m['amount']=max(Decimal(0),credit)
            if key=='F' and m['previous']<m['base']:
                chosen.remove(j)
    for j in gone:
        if j in chosen:
            why[j] = 3 if j in fresh else 2
        else:
            why[j] = 1 if j in fresh else 5 if j in prior else 4
    if p.meeting or gone-chosen:
        final = chosen|(p.base&active)
        order = p.first + sorted(p.base-set(p.first))
        for j in order:
            if len(final)<3 and j in p.base:
                final.add(j)

        return final
    if gone:
        return old
