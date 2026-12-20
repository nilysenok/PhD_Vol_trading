"""One qualifying half hour is enough. Never advance on a rejected opening."""
import numpy as np
from k12dev import past
from book import Rule,price,charge
from series04.longbook import block,GROUPS,PAIRS
from series04.rules180 import scale,normalized

FILES=('at_open.py','../series04/rules180.py')
MATCH=False
VARIABLE=True
SLOTS=np.arange(7,41,3)


def moves(p,slots=SLOTS):
    x=np.log(p.close[:,:,slots+2]/p.open[:,:,slots])
    good=np.logical_and.reduce([p.present[:,:,slots+t] for t in range(3)])
    return np.where(good,x,np.nan)


def history(x):
    shape=x.shape
    y=x.reshape(len(x),-1)
    return past(y,60,120).reshape(shape),past(y,60,120,True).reshape(shape)


def shocks(p):
    z=moves(p)
    m,s=history(z)
    return z,s,(s>0)&(z<0)&(z<m-3*s)


def choose(p,key,z,s,valid):
    signal=block(p,valid.any(2),4)
    indices=valid.argmax(2)
    positions=np.where(signal)
    t=indices[positions]
    slot=SLOTS[t]
    entry=np.full(signal.shape,2)
    entry[positions]=slot+3
    p.entries[key]=entry
    ref,loss,scale=[np.full(signal.shape,np.nan) for _ in range(3)]
    ref[positions]=p.open[(*positions,slot)]
    loss[positions]=z[(*positions,t)]
    scale[positions]=s[(*positions,t)]
    return Rule(ref,loss,scale,signal,signal,np.full_like(loss,np.inf),np.full_like(loss,224),
                2,52,'multi')


def run(p,z,s,masks):
    p.entries={}
    return {k:choose(p,k,z,s,b) for k,b in zip('ABCD',masks)}


def rules(p):
    z,s,u=shocks(p)
    y=p.close
    g=y[:,:,0]
    a=y[:,:,6]>g
    b=np.stack([(y[:,:,h-6:h]>g[:,:,None]).all(2) for h in SLOTS],2)
    prior=np.roll(p.high[:,:,1:53].max(2),1,0)
    c=np.stack([(y[:,:,1:h]>prior[:,:,None]).any(2) for h in SLOTS],2)
    return run(p,z,s,[u&a[:,:,None],u&b,u&c,u])


def hour(p,x,cfg):
    count=np.zeros(2,int)
    cash=np.zeros(2,np.int64)
    excess=np.zeros(2)
    for r in x:
        d,j=int(r['day']),int(r['j'])
        i=d+p.first
        buy=int(r['buy'])
        h,t=divmod(int(r['sell']),54)
        slots=np.flatnonzero(p.present[i,j,buy+6:53])
        if not len(slots):
            continue
        early=buy+6+slots[0]
        v,m,w=p.market[i,buy,0],p.market[i,early,0],p.market[i+h,t,0]
        if not np.isfinite(v+m+w):
            continue
        q=int(r['q'])
        pay=sum(charge(q,price(r['o'],cfg.bp)))
        credit,fee=charge(q,price(p.open[i,j,early],-cfg.bp))
        gain=credit-fee-pay
        a=int(d>=p.split)
        cash[a]+=gain
        excess[a]+=(r['net']-gain-r['debit']*((w-m)/v))/100
        count[a]+=1
    return dict(observed=count,hour=cash/100,beyond=excess)


def spans(p,x):
    begin=np.full((len(p.days),17),54)
    end=np.zeros_like(begin)
    for r in x:
        d,j=int(r['day']),int(r['j'])
        h,t=divmod(int(r['sell']),54)
        begin[d:d+h+1,j]=0
        begin[d,j]=r['buy']
        end[d:d+h+1,j]=54
        end[d+h,j]=t
    return begin,end


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    a0,z0=spans(p,d[d['q']>0])
    for key,v in b.items():
        x=v[v['q']>0]
        i,j=x['day']+p.first,x['j']
        a,z=spans(p,x)
        common=arr['D']['q'][x['day'],j]>0
        t=extra[key]=hour(p,x,cfg)
        t.update(common=common.sum(),different=x['net'][~common].sum()/100,
                 same=x['net'][common].sum()/100,days=(arr[key]['active']&arr['D']['active']).sum(),
                 intersect=(np.minimum(z,z0)>np.maximum(a,a0)).sum(),
                 changed=(p.lot[i,j]!=p.lot[i-1,j]).sum(),
                 daily_change=(p.daily[i,j]!=p.daily[i-1,j]).sum(),
                 conflict=(x['q']%p.daily[i,j]!=0).sum(),
                 comparison=normalized(scale(p,x),scale(p,d)))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,period=min(t['hour'])>0 or min(t['beyond'])>0)


def power(k,s):
    return min(s['extra'][k]['observed'])>=20
