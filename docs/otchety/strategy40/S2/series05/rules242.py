"""One passive order, at most one separately priced order after cancellation."""
from decimal import Decimal
import numpy as np
from dataclasses import replace
from book import cents,charge,price
from k12dev import cap
from .rules240 import VARIABLE,PAIRS,morning,FILES as PRIOR

FILES=(*PRIOR,'rules240.py')
GROUPS=[tuple('ABCD'),('U',),('V',),('W',)]
FIELDS=[('primary','i2'),('passive','f8'),('posted','i8'),('frozen','i8'),('reason','U12'),
        ('cancel_after','i2'),('cancelled','i2'),('retry','i2'),('reposted','i8')]


def bounds(p,key,i,j,cfg,avail):
    if key not in 'CW':
        return avail
    return np.minimum(cap(p,2+cfg.delay,cfg.upper)[i,j],cap(p,4+2*cfg.delay,cfg.upper)[i,j])


def submit(p,key,i,j,k,budget,lot,cfg,row):
    if row['retry']:
        assert row['frozen']==cents(budget) and k==row['retry'] and k>row['cancelled']
        guard=Decimal(str(row['passive']))*Decimal('1.005')
        q=int(budget//(price(guard,cfg.bp)*lot))*lot
        row['reposted']=q
        if not q:
            row['status']='sub_lot'
        elif not p.present[i,j,k]:
            row['status']='no_open'
        elif Decimal(str(p.open[i,j,k]))>guard:
            row['status']='guard'
        else:
            o=p.open[i,j,k]
            return o,price(o,cfg.bp),q
        return None
    assert k==2+cfg.delay
    level=(p.low if key in 'BV' else p.close)[i,j,1]
    paid=Decimal(str(level))
    q=int(budget//(paid*lot))*lot
    row['primary'],row['passive'],row['posted'],row['frozen']=k,level,q,cents(budget)
    if not q:
        why='sub_lot'
    elif not p.present[i,j,k]:
        why='no_open'
    elif p.low[i,j,k]>=level:
        why='no_fill'
    elif key in 'UVW' and p.open[i,j,k]>=level:
        why='uncertain'
    else:
        return level,paid,q
    row['reason']=row['status']=why
    if why in ('uncertain','no_fill'):
        row['cancel_after'],row['cancelled']=k,k+1
    return None


def retry(p,key,r,cfg):
    if key not in 'CW' or r['reason']!='no_fill':
        return False
    r['retry']=r['cancelled']+1+cfg.delay
    return True


def rules(p):
    n=morning(p)
    e=n.signal&(p.close[:,:,1]<p.close[:,:,0])
    d=replace(n,signal=e,accept=e)
    p.entries={k:np.full(e.shape,2) for k in 'ABCDUVW'}
    p.ceiling=bounds
    p.extra_fields=FIELDS
    p.submit=submit
    p.retry=retry
    p.order_type=lambda k,r:'market' if k=='D' or r['retry'] else 'limit'
    return dict.fromkeys('ABCDUVW',d)


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k in 'ABCUVW':
        x=b[k]
        posted=x['posted']>0
        passive=x['route']=='limit'
        repeated=x['retry']>0
        active=(x['q']>0)&repeated
        m=x['q']>0
        assert np.array_equal(passive|active,m) and not (repeated&passive).any()
        assert np.all(x['limit'][posted]==x['frozen'][posted])
        fee=below=0
        for v in x[passive]:
            q=int(v['q'])
            fee+=sum(charge(q,price(v['o'],cfg.bp)))-sum(charge(q,price(v['o'],0)))
            below+=int(p.open[v['day']+p.first,v['j'],v['buy']]<v['o'])
        extra[k]=dict(limits=passive.sum(),immediate=below,saved=fee/100,sent=posted.sum(),
                      second=repeated.sum(),filled=active.sum(),retry_net=x['net'][active].sum()/100,
                      omitted=d['net'][~m].sum()/100,ambiguous=(x['reason']=='uncertain').sum())
    return extra


def checks(k,s):
    t=s['base']
    net=t['arms']
    d=net['D']['net']
    return dict(shifted=net[k]['net']-t['extra'][k]['saved']>d,
                open_only=net[dict(A='U',B='V',C='W')[k]]['net']>d)
