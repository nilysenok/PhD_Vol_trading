"""One-bar bid, real expiry, and one optional subsequent protected purchase."""
from dataclasses import replace
from decimal import Decimal
import numpy as np
from k12dev import cap
from book import price,cents,charge
from series04.longbook import fill
from .corridor import VARIABLE,coverage,preparation,choose,departure,install,submit,scale,normalized

KEYS='ABCTUWX'
GROUPS=[tuple(KEYS)]
PAIRS=[(k,'T',0.) for k in 'ABC']
FILES=('verify_bid.py','test_bid.py','../series05/verify_orders.py')
MATCH=False


def bounds(p,k,i,j,cfg,normal):
    if k not in 'ACUX':
        return normal
    first=int(p.clock[i,j])+cfg.delay
    return np.minimum(cap(p,first,cfg.upper)[i,j],cap(p,first+2+cfg.delay,cfg.upper)[i,j])


def send(p,k,i,j,t,budget,lot,cfg,a):
    h=int(p.clock[i,j])
    if a['retry']:
        assert a['frozen']==cents(budget) and a['cancelled']<t==a['retry']
        guard=Decimal(str(a['bid']))*Decimal('1.005')
        q=int(budget//(price(guard,cfg.bp)*lot))*lot
        a['reposted'],a['guard']=q,float(guard)
        if not q:
            a['status']='sub_lot'
        elif not p.present[i,j,t]:
            a['status']='no_open'
        elif Decimal(str(p.open[i,j,t]))>guard:
            a['status']='guard'
        else:
            o=p.open[i,j,t]
            return o,price(o,cfg.bp),q
        return None
    a['frozen']=cents(budget)
    if k=='T':
        return submit(p,k,i,j,t,budget,lot,cfg,a)
    value=p.low[i,j,h-3:h].min() if k in 'BW' else p.close[i,j,h-1]
    paid=Decimal(str(value))
    qty=int(budget//(paid*lot))*lot
    a['bid'],a['posted']=value,qty
    reason=('sub_lot' if not qty else 'no_open' if not p.present[i,j,t] else
            'no_fill' if p.low[i,j,t]>=value else 'uncertain' if k in 'UWX' and p.open[i,j,t]>=value else '')
    if not reason:
        return value,paid,qty
    a['status']=reason
    if reason in ('no_fill','uncertain'):
        a['cancel_after'],a['cancelled']=t,t+1
    return None


def secondary(p,k,a,r,cfg,money,w):
    i,j=p.first+a['day'],a['j']
    if not a['q']:
        a['reason']=a['status']
    if k not in 'CX' or a['reason']!='no_fill' or not p.close[i,j,a['cancelled']]<a['floor']:
        return r.entry
    t=int(a['cancelled'])+1
    a['retry']=t+cfg.delay
    fill(p,a,replace(r,entry=t),cfg,money,cap(p,t+cfg.delay,cfg.upper),w,k)
    return t


def rules(p):
    h=p.clock=choose(p,dict(T=departure))['T']
    out=install(p,dict.fromkeys(KEYS,h),lambda p,k,i,j,*args:int(h[i,j])+6)
    for k in 'BW':
        m=out[k].signal
        p.entries[k][m]+=1
        i,j=np.where(m)
        out[k].accept[i,j]=p.present[i,j,h[i,j]]
    p.extra_fields.extend([('primary','i2'),('bid','f8'),('frozen','i8'),('reason','U12'),
                           ('cancel_after','i2'),('cancelled','i2'),('retry','i2'),('reposted','i8')])
    def init(p,k,a,cfg,earlier):
        preparation(p,k,a,cfg,earlier)
        a['primary']=p.entries[k][a['day']+p.first,a['j']]+cfg.delay
    p.ceiling,p.submit,p.secondary,p.prepare=bounds,send,secondary,init
    p.market_only=False
    p.order_type=lambda k,r:'market' if k=='T' or r['retry'] else 'limit'
    return out


def expense(r,q,cfg,all_market=False):
    return sum(charge(int(q),price(r['o'],cfg.bp if all_market or r['route']=='market' else 0)))


def parts(p,x,y,cfg):
    z=np.zeros((2,12),np.int64)
    for r,s in zip(x,y):
        assert (r['day'],r['j'])==(s['day'],s['j'])
        h=z[int(r['day']>=p.split)]
        if r['q'] and s['q']:
            assert r['sell']==s['sell'] and r['x']==s['x']
            q=min(r['q'],s['q'])
            quote=expense(s,q,cfg)-expense(r,q,cfg)
            h[0]+=int(r['buy']!=s['buy'] or r['o']!=s['o'])
            h[1:4]+=[1,quote,r['net']-s['net']-quote]
        elif r['q'] or s['q']:
            h[0]+=1
            j=4 if r['q'] else 6
            h[j:j+2]+=[1,r['net'] if r['q'] else s['net']]
        if r['q'] and r['route']=='limit':
            h[8:10]+=[1,expense(r,r['q'],cfg,True)-expense(r,r['q'],cfg)]
        if r['retry'] and r['q']:
            h[10:]+=[1,r['net']]
    assert z[:,[2,3,5]].sum()-z[:,7].sum()==x['net'].sum()-y['net'].sum()
    return z/[1,1,100,100,1,100,1,100,1,100,1,100]


def detail(p,b,arr,cfg):
    z={}
    for k,x in b.items():
        t=z[k]=dict(bid=parts(p,x,b['T'],cfg))
        if k in 'ABC':
            t['comparison']=normalized(scale(p,x),scale(p,b['T']))
        if k=='C':
            assert np.array_equal(x['frozen'],b['A']['frozen']) and np.array_equal(x['posted'],b['A']['posted'])
            assert np.array_equal(x['net']-b['A']['net'],x['net']*(x['retry']>0))
        t['cash']=[m.sum()/100 for m in np.split(arr[k]['net']-arr['T']['net'],[p.split])]
        t['reasons']={v:int((x['reason']==v).sum()) for v in np.unique(x['reason'])}
    return z


def checks(k,s):
    e=s['base']['extra']
    t=e[k]
    return dict(relative=min(t['comparison'])>0,strict=min(e[dict(A='U',B='W',C='X')[k]]['cash'])>0,
                paid=min(t['cash']-t['bid'][:,9])>0,retry=k!='C' or min(t['bid'][:,11])>0)


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,KEYS) and min(t['paired'])>=20 and min(t['bid'][:,0])>=10
            and (k!='C' or min(t['bid'][:,10])>=10))
