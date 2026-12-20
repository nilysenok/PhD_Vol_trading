"""Reconcile entry cohorts, financial charges and evening substitution separately."""
from collections import Counter
from decimal import Decimal as D
from itertools import product
from .ledger import PATHS,DAY,PARTS,numeric
from .decisions import natural

PART=('R',*PARTS)
FIELDS=('gn','gi','b','dv','fee','rf','net','xs')
KINDS=('all','DAY','NIGHT','prompt')
PORT=D('2e-12')


class Compare:
    def __init__(self):
        self.counter=Counter()
        self.peak=D(0)

    def close(self,x,y,unit):
        gap=abs(D(x)-D(y))/unit
        self.counter[str(unit)]+=1
        self.peak=max(self.peak,gap)
        assert gap<=PORT,(x,y,unit)

    def money(self,x,y):
        self.close(x,y,1)


def bundle(row,check,prefix='',suffix='',base=1):
    values={k:numeric(row[prefix+k+suffix]) for k in FIELDS}
    values['gross']=sum(values[k] for k in FIELDS[:4])
    check.close(values['gross']-values['fee'],values['net'],base)
    check.close(values['net']-values['rf'],values['xs'],base)
    return values


def units(row,check):
    v=bundle(row,check)
    n,closed,sides=[natural(row[k]) for k in ('buys','closed','sides')]
    assert closed<=n and sides==n+closed
    check.money(v['fee'],D('0.0005')*sides/17)
    for k,target,d in [('unit',v['gross'],n),('paid',v['fee'],n),
                       ('hurdle',v['fee']+v['rf'],n),('breakeven',v['gross']-v['rf'],sides)]:
        if d:
            check.close(numeric(row[k]),target*170000/d,10000)
        else:
            assert row[k]==''
    for b in (1,5):
        check.money(numeric(row['stress'+str(b)]),v['xs']-D(b)*sides/170000)
    return dict(n=n,closed=closed,net_pp=str(100*v['net']),X_pp=str(100*v['xs']),
                gross=row['unit'],paid=row['paid'],hurdle=row['hurdle'],
                net_bp=str(v['net']*170000/n) if n else None)


def join(row,others,check):
    for k in FIELDS:
        for field in [k,'daily_'+k]:
            check.money(numeric(row[field]),sum(numeric(r[field]) for r in others))
    for k in ('buys','closed','sides'):
        assert natural(row[k])==sum(natural(r[k]) for r in others)


def verify(data,check):
    amt=data['amounts']
    eve=data['evening']
    assert set(amt)==set(product(PATHS,PART,KINDS))
    assert set(eve)==set(product(['E_'+k for k in DAY],PART))
    facts={}
    for (path,period,kind),r in amt.items():
        v=units(r,check)
        bundle(r,check,'daily_')
        if (path in DAY and kind=='NIGHT') or (path=='REF' and kind in ('DAY','prompt')):
            assert v['n']==0
        if kind=='prompt':
            assert v['n']==v['closed']<=natural(amt[path,period,'DAY']['buys'])
        if kind=='all':
            join(r,[amt[path,period,k] for k in ('DAY','NIGHT')],check)
        if period=='R':
            join(r,[amt[path,p,kind] for p in PARTS],check)
            for k in FIELDS:
                check.money(numeric(r[k]),numeric(r['daily_'+k]))
        if kind in ('DAY','prompt') and path.removeprefix('E_') in ('A','B','C'):
            facts['/'.join((path,period,kind))]=v
    differences={}
    for (path,period),r in eve.items():
        n=natural(r['day_buys'])
        assert n==natural(amt[path,period,'DAY']['buys'])
        day,change,diff=[bundle(r,check,suffix='_'+key) for key in ('day','night','delta')]
        for k in FIELDS:
            own,baseline=[numeric(amt[p,period,'all']['daily_'+k]) for p in (path,'REF')]
            check.money(day[k]+change[k],diff[k])
            check.money(own-baseline,diff[k])
            check.money(day[k],numeric(amt[path,period,'DAY']['daily_'+k]))
        if path[2:] in ('A','B','C'):
            differences[path+'/'+period]=[str(100*x[k]) for k in ('net','xs') for x in (day,change,diff)]
    return dict(day=facts,evening=differences)
