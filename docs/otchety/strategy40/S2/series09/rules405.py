"""Resting sell orders posted after an observed purchase, with strict price passage."""
from decimal import Decimal
import numpy as np
from book import price,charge,cents
from .corridor import VARIABLE,coverage,preparation,choose,departure,install

KEYS='ABCTFUW'
GROUPS=[tuple(KEYS)]
PAIRS=[(k,'T',0.) for k in 'ABC']
FILES=('verify_offer.py','test_offer.py')


def plan(p,k,i,j,b,hit,cfg):
    x=p.current
    delay=cfg.delay
    def first(mask):
        return b+int(mask.argmax()) if mask.any() else -1
    if k in 'TC':
        t=hit if k=='T' else first(p.low[i,j,b:51]>x['center'])
        x['trigger']=t
        if t>=0:
            return t+1
    if k in 'ABUW':
        low=k in 'AU'
        t=b if low else first(p.close[i,j,b:51]>p.open[i,j,b])
        x['trigger']=t
        start=t+1+delay
        if t>=0 and start<=50:
            target=x['floor' if low else 'center']
            x['offer_due'],x['offer']=start,target
            test=p.open if k in 'UW' else p.high
            ok=p.present[i,j,start:51]&(test[i,j,start:51]>target)
            if ok.any():
                slot=start+int(ok.argmax())
                x['passive']=True
                x['intrabar']=p.open[i,j,slot]<=target
                return slot-delay
    return 51


def update(p,k,a,r,cfg,money,w):
    if a['passive']:
        assert a['q']>0 and not a['early_miss'] and a['sell']<=50
        a['early_due']=a['due']=a['offer_due']
        a['bars']+=int(a['intrabar'])
        a['x']=a['offer']
        q=int(a['q'])
        pay,fee=charge(q,price(a['o'],cfg.bp))
        receive,commission=charge(q,price(a['x'],0))
        a['gross']=cents(q*(Decimal(str(a['x']))-Decimal(str(a['o']))))
        a['net']=receive-commission-pay-fee
        a['fee'],a['credit']=fee+commission,receive
    return r.entry


def rules(p):
    hours=choose(p,dict(T=departure))['T']
    out=install(p,dict.fromkeys(KEYS,hours),plan)
    p.extra_fields.extend([('trigger','i2'),('offer','f8'),('offer_due','i2'),
                           ('passive','?'),('intrabar','?')])
    def init(p,k,a,cfg,earlier):
        preparation(p,k,a,cfg,earlier)
        a['trigger']=-1
    p.prepare,p.secondary=init,update
    return out


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABCUW':
        x,y,f=b[k],b['T'],b['F']
        a=np.zeros((2,12),np.int64)
        indexed=np.zeros((2,3))
        other=b[dict(A='U',B='W').get(k,k)]
        for label in ('day','j','buy','limit','posted','guard','o','q','debit','hit'):
            assert np.array_equal(x[label],y[label]) and np.array_equal(x[label],f[label])
        for r,t,e,u in zip(x,y,f,other):
            if not r['q']:
                continue
            d,j=int(r['day']),r['j']
            i=p.first+d
            side=int(d>=p.split)
            amount=int(r['net']-t['net'])
            passive=r['passive']
            penalty=0
            if passive:
                def credit(bp):
                    cash,fee=charge(int(r['q']),price(r['x'],-bp))
                    return cash-fee
                penalty=credit(0)-credit(cfg.bp)
            changed=t['sell']!=r['sell'] or t['x']!=r['x']
            clean=not (r['over_in'] or r['over_out'] or t['over_out'])
            a[side]+=[int(changed),amount,int(r['offer_due']>0),int(passive),int(r['intrabar']),
                      r['net']-u['net'],penalty,r['net']-e['net'],amount if clean else 0,
                      amount if r['intrabar'] else 0,r['net'] if r['intrabar'] else 0,int(passive and r['over_out'])]
            start=p.market[i,r['buy'],0]
            m=p.market[i+r['sell']//54,r['sell']%54]
            v=p.market[i+e['sell']//54,e['sell']%54,0]
            end=m[3] if r['intrabar'] else m[0]
            if np.isfinite(start+m[0]+v+end):
                indexed[side]+=[1,r['net']-e['net']-r['debit']*(m[0]-v)/start,
                                r['net']-e['net']-r['debit']*(end-v)/start]
        extra[k]=dict(exits=a/[1,100,1,1,1,100,100,100,100,100,100,1],against_f=indexed/[1,100,100],
                      fixed=[m.sum()/100 for m in np.split(arr[k]['net']-arr['F']['net'],[p.split])])
    return extra


def checks(k,s):
    e=s['base']['extra']
    t=e[k]
    result=dict(fixed=min(t['fixed'])>0,benchmark=t['against_f'][:,1:].min()>0)
    if k in 'AB':
        strict=e[dict(A='U',B='W')[k]]
        result.update(strict=min(strict['exits'][:,1])>0,paid=min(t['exits'][:,1]-t['exits'][:,6])>0)
    return result


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,'TFUW') and min(t['exits'][:,0])>=10 and min(t['against_f'][:,0])>=20
            and (k=='C' or min(t['exits'][:,3])>=10))
