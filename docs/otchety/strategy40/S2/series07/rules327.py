"""One standing limit, with an explicit close-time cancellation and an open-only stress."""
from decimal import Decimal
import numpy as np
from k12dev import cap
from book import cents,charge,price
from .late import fall,create,VARIABLE,FILES,coverage
from .orders import submit as protected,compare

KEYS='ABCUTVW'
GROUPS=[tuple(KEYS)]
CONTROL=dict(zip('ABC','TVW'))
PAIRS=[(k,'U',0.) for k in 'ABC']


def ceiling(p,key,i,j,cfg,normal):
    if key not in 'BCVW':
        return normal
    return np.minimum(cap(p,46+cfg.delay,cfg.upper)[i,j],cap(p,47+cfg.delay,cfg.upper)[i,j])


def submit(p,key,i,j,k,budget,lot,cfg,r):
    if key=='U':
        return protected(p,key,i,j,k,budget,lot,cfg,r)
    e=p.close[i,j,45]
    paid=Decimal(str(e))
    q=int(budget//(paid*lot))*lot
    first=k==46+cfg.delay
    if first:
        r['primary'],r['passive'],r['posted'],r['frozen']=k,e,q,cents(budget)
    else:
        assert k==r['primary']+1 and r['reason']=='no_fill'
        assert (r['passive'],r['posted'],r['frozen'])==(e,q,cents(budget)) and q>0
    r['expired']=k+1 if q else 0
    if not q:
        why='sub_lot'
    elif not p.present[i,j,k]:
        why='no_open'
    elif p.low[i,j,k]>=e:
        why='no_fill'
        if first and key in 'CW' and p.close[i,j,k]>e:
            r['cancel_after'],r['cancelled']=k,k+1
            why='rebound'
    elif key in 'TVW' and p.open[i,j,k]>=e:
        why='uncertain'
    else:
        if first:
            r['reason']='filled'
        return e,paid,q
    if first:
        r['reason']=why
    r['status']=why
    return None


def assign(p,events):
    r=create(p,dict.fromkeys(KEYS,events))
    p.market_only=False
    p.ceiling=ceiling
    p.submit=submit
    p.carry_order=lambda k,x:k in 'BCVW' and x['reason']=='no_fill'
    p.order_type=lambda k,x:'market' if k=='U' else 'limit'
    p.extra_fields.extend([('primary','i2'),('passive','f8'),('frozen','i8'),
            ('reason','U12'),('expired','i2'),('cancel_after','i2'),('cancelled','i2')])
    return r


def rules(p):
    return assign(p,fall(p,43,46))


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABCTVW':
        x=b[k]
        yes=x['q']>0
        second=(x['buy']>x['primary'])&yes
        drop=(x['cancelled']>0)&(b['B']['q']>0)
        margin=x['net']-b['U']['net']
        stress=margin.copy()
        below=0
        for n in np.flatnonzero(yes):
            r=x[n]
            q=int(r['q'])
            loss=sum(charge(q,price(r['o'],cfg.bp)))-sum(charge(q,price(r['o'],0)))
            stress[n]-=loss
            below+=int(p.open[r['day']+p.first,r['j'],r['buy']]<r['o'])
        halves=(x['day']<p.split,x['day']>=p.split)
        action=yes if k in 'AT' else second if k in 'BV' else drop
        z=extra[k]=dict(immediate=below,saved=(margin-stress).sum()/100,
               added=second.sum(),cancel=(x['cancelled']>0).sum(),missed=b['B']['net'][drop].sum()/100,
               sent=(x['posted']>0).sum(),actions=[(m&action).sum() for m in halves],
               expensive=[stress[m].sum()/100 for m in halves],advantage=[margin[m].sum()/100 for m in halves],
               **compare(p,x,b['U'],cfg))
        if k in 'BC':
            z['earlier']=compare(p,x,b['A' if k=='B' else 'B'],cfg)
    return extra


def checks(k,s):
    t=s['base']['extra']
    return dict(expensive=min(t[k]['expensive'])>0,strict=min(t[CONTROL[k]]['advantage'])>0)


def power(k,s):
    return coverage(s,'U'+CONTROL[k]) and min(s['extra'][k]['actions'])>=10
