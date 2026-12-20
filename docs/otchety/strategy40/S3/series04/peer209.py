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
        ledger=s.setdefault('ledger',{})
        for j in list(ledger):
            if j not in p.prev:
                del ledger[j]
        for j in p.prev:
            record=ledger.setdefault(j,dict(active=False,n=0,bought=[],closed=None,before=False))
            for hour in range(9):
                amount=round(d['hour_o'][i-1,hour,j],12)
                if not math.isfinite(amount):
                    continue
                trade=fills[-9+hour,j]
                if trade==1:
                    if not record.get('off'):
                        record['before']=True
                    record['bought'].append(amount)
                if trade==-1 and record['bought']:
                    record['closed']=amount>record['bought'][-1]
                status=d['hour_k'][i-1,hour,j]
                if status and not record['active']:
                    record['n']+=1
                if not status and record['active']:
                    record['off']=True
                record['active']=status
        for j in fresh:
            z=ledger[j]
            count=len(z['bought'])
            if not dict(A=count==1,B=z['n']>=2 and count>=1 and not z['before'],
                        C=count>=2 and z['closed'],E=z['n']==1,F=z['n']>=2)[key]:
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
