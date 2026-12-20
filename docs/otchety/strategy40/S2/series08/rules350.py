"""Sale and later order on distinct pre-funded halves of each name."""
from dataclasses import replace
import numpy as np
from book import Rule,price,charge
from series07.at_open import mixed
from series07.late import fall
from .rules348 import (setup as initial,source,block,evening,coverage,VARIABLE,
                       PAIRS,GROUPS,MATCH,pairs,FILES as OLD)

FILES=(*OLD,'rules348.py')


def schedule(p):
    shape=p.close.shape[:2]
    assigned=np.zeros(shape,int)
    for t in range(10,41,3):
        assigned[(assigned==0)&fall(p,t,t+3)]=t+3
    return assigned


def available(k,owner):
    if not owner['q']:
        return -1
    t=int(owner['sell'])-216
    assert 8<=t<=52
    return t if t<dict(A=51,B=10,C=54,W=54)[k] else -1


def setup(p,src,h,n,hits):
    r=initial(p,src,h,n,{},False)
    first=p.prepare
    p.extra_fields.extend([('effective','i1'),('source_sell','i2')])
    p.adjust=True
    reasons={}
    for k in 'ABCW':
        lag=4 if k in 'AB' else 5
        active=np.roll(r['T'].signal,lag,0)
        t=dict(A=51,B=np.where(hits>0,hits,43),C=2,W=2)[k]
        clock=p.entries[k]=np.where(active,t,2)
        p.trigger[k]=np.roll(p.trigger['T'],lag,0)
        reason=reasons[k]=np.full(active.shape,'order',dtype='U14')
        if k=='B':
            reason[hits==0]='no_hit'
        if k=='C':
            f=p.close[:,:,1]
            e=np.roll(p.close[:,:,45],1,0)
            reason[~np.isfinite(f+e)]='no_price'
            reason[f>=e]='no_confirm'
        ok=np.isfinite(np.take_along_axis(p.close,(clock-1)[:,:,None],2)[:,:,0])
        reason[(reason=='order')&~ok]='no_guard'
        for i,j in zip(*np.where(active)):
            if n[i-lag:i-lag+4,j].any():
                reason[i,j]='N'
        fields=[np.roll(getattr(r['T'],v),lag,0) for v in ('reference','shock','scale')]
        r[k]=Rule(*fields,active,active&(reason=='order'),src.target,
                  np.full_like(src.anchor,(8-lag)*54+8),2,52,'multi')
    def prepare(p,k,row,cfg,earlier):
        row['effective'],row['source_sell']=1,-1
        if k in 'TUX':
            first(p,k,row,cfg,earlier)
            return
        i,j=p.first+row['day'],row['j']
        d=row['trigger_day']=p.trigger[k][i,j]
        owner=p.initial[d,j]
        slot=available(k,owner)
        row['source_sell']=slot
        row['effective']=int(slot>=0)
        row['reason']=reasons[k][i,j]
        row['nday'],row['release']=owner['nday'],d+8
    p.prepare=prepare
    return r


def rules(p):
    return setup(p,*source(p),block(p,evening(p)[2],5),schedule(p))


def trade(p,r,cfg,groups):
    half=replace(cfg,capital=cfg.capital//2)
    assert half.reserve==cfg.reserve//2
    def run(keys,config):
        return mixed(p,{k:r[k] for k in keys},config,[g for g in groups if g[0] in keys])
    out=run('TU',half)
    p.initial={(v['day'],v['j']):v for v in out['T']}
    out.update(run('ABCW',half))
    out.update(run('X',cfg))
    p.scenario=cfg
    return out


def contrast(p,x,y,cfg):
    assert np.array_equal(x['trigger_day'],y['trigger_day']) and np.array_equal(x['j'],y['j'])
    columns='common matched equal quote size plus minus shifted'.split()
    data=np.zeros((2,len(columns)))
    for a,b in zip(x,y):
        half=data[int(a['trigger_day']>=p.split)]
        if not (a['q'] and b['q']):
            half[5:7]+=[a['net'],b['net']]
            continue
        assert a['x']==b['x'] and a['day']+a['sell']//54==b['day']+b['sell']//54
        q=int(min(a['q'],b['q']))
        def cost(v):
            return sum(charge(q,price(v['o'],cfg.bp)))
        def value(v):
            i=int(v['day'])+p.first
            index=p.market[i+v['sell']//54,v['sell']%54,0]/p.market[i,v['buy'],0]
            return v['net']/v['debit']-(index-1)
        gain=(value(a)-value(b))*min(a['debit'],b['debit'])
        paired=np.isfinite(gain)
        quote=cost(b)-cost(a)
        half[:5]+=[1,int(paired),gain if paired else 0,quote,a['net']-b['net']-quote]
        half[7]+=int(a['day']!=b['day'] or a['buy']!=b['buy'])
    assert (data[:,3:6].sum()-data[:,6].sum())==x['net'].sum()-y['net'].sum()
    return {f:v/100 if i in range(2,7) else v.astype(int) for i,(f,v) in enumerate(zip(columns,data.T))}


def detail(p,b,arr,cfg):
    extra={'U':pairs(p,b['U'],b['T'])}
    for k in 'ABCW':
        x,y=arr[k],arr['T']
        paid=x['net']+y['net']
        exp=x['exp']+y['exp']
        assert exp.max()<=1
        z=extra[k]=dict(combined=[m.sum()/100 for m in np.split(paid,[p.split])],
              frequent=[m.sum()/100 for m in np.split(paid-arr['X']['net'],[p.split])],
              combined_exp=100*exp.mean(),combined_days=(x['active']|y['active']).sum(),
              same_day=(x['active']&y['active']).sum(),denied=(b[k]['effective']==0).sum())
        if k!='W':
            z.update(contrast(p,b[k],b['W'],cfg))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(t['equal'])>0,action=max(t['minus'])<0 if k=='C' else min(t['quote'])>0)


def power(k,s):
    return coverage(s,'TUXW') and min(s['extra'][k]['matched'])>=20
