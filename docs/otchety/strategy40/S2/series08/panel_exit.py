"""Chronological purchases, decisions and cash receipts on the dynamic calendar."""
from dataclasses import replace
import numpy as np
from k12dev import cap,M
from book import FIELDS,SCENARIOS
from series04.longbook import fill,EXTRA
from .crowd import purchase,mask,FILES as OLD
from .dynamic import (VARIABLE,MATCH,calendar,build as initial,source,block,evening,changes,
                      detail as summary,coverage)

FILES=(*OLD,'panel_exit.py','verify_panel.py','test_panel.py')
KEYS='ABCTUX'
GROUPS=[(k,) for k in KEYS]
PAIRS=[(k,'T',0.) for k in 'ABC']


def build(p,src,h,n,decision,keys=KEYS):
    p.decision=decision
    p.fixed={'U'}
    out=initial(p,src,h,n,None,None,keys)
    p.meta.extend([('owners','i4')])
    return out


def make(p,decision,keys=KEYS):
    return build(p,*source(p),block(p,evening(p)[2],5),decision,keys)


def run(p,k,rule,cfg):
    stream=rule.signal[p.first:]
    width=4 if k=='X' else 8
    cols=calendar(stream.shape)
    out=np.zeros(stream.sum(),dtype=FIELDS+EXTRA+p.meta)
    if 'last_paid' in out.dtype.names:
        out['last_paid']=-1
    weight=np.ones_like(rule.reference)
    wallet=[cfg.reserve]*M
    previous={}
    pending={}
    owners={}
    count=0
    def submit(a,budget):
        slot=int(p.entries[k][p.first+a['day'],a['j']])
        fill(p,a,replace(rule,entry=slot),cfg,budget,cap(p,slot+cfg.delay,cfg.upper),weight,k)
    for d in range(len(stream)):
        i=p.first+d
        for j,a in list(owners.items()):
            if 0<=a['sold_at']<d*54:
                wallet[j]+=int(a['net'])
                del owners[j]
        today=pending.pop(d,[])
        for a,budget in today:
            j=int(a['j'])
            a['owners']=mask(owners)
            hit=np.flatnonzero(p.n[i-4:i,j])
            if k!='X' and len(hit):
                a['nday']=d-4+int(hit[0])
            longer=k!='X' and not len(hit) and p.decision(p,k,d,j,owners,a,cfg)
            due=440 if longer else 224
            p.execute=lambda *args:due
            initial=tuple(a[field] for field in ('q','buy','debit','posted','guard','o'))
            submit(a,budget)
            assert initial==tuple(a[field] for field in ('q','buy','debit','posted','guard','o'))
            a['route']='market'
            a['sold_at']=(d-4)*54+int(a['sell'])
            if k not in p.fixed:
                a['release']=int(a['sold_at'])//54
            assert a['release']>=int(a['sold_at'])//54
        for name in np.flatnonzero(stream[d]):
            j=int(name)
            slot=int(p.entries[k][i,j])
            known=cols['known_at'][d,j]=54*d+slot
            prior=previous.get(j)
            code=1
            if prior is not None:
                cols['previous'][d,j]=prior['day']
                on=bool(prior['q']) and (prior['sold_at']<0 or prior['sold_at']>=known)
                last=int(prior['day'])+width if on else int(prior['release'])
                cols['last'][d,j]=last
                if d<=last:
                    code=3 if on else 4 if prior['q'] else 5
            if d+width>=len(stream):
                code=2
            cols['reason'][d,j]=code
            if code!=1:
                continue
            assert j not in owners
            cols['accepted'][d,j]=True
            a=out[count]
            count+=1
            a['day'],a['j'],a['release'],a['known_at']=d,j,d+width,known
            a['nday']=a['sold_at']=a['previous_at']=a['prev_release']=-1
            if prior is not None:
                a['previous_at'],a['prev_release']=prior['sold_at'],prior['release']
            budget=min(wallet[j],cfg.reserve)
            p.special_fill=purchase
            submit(a,budget)
            del p.special_fill
            if a['q']:
                pending.setdefault(d+4,[]).append((a,budget))
                owners[j]=a
            previous[j]=a
    assert not pending
    return out[:count],cols


def trade(p,rules,cfg,groups):
    p.scenario=cfg
    b={}
    p.calendars={}
    arrays={}
    for k in getattr(p,'sequence',list(rules)):
        b[k],m=run(p,k,rules[k],cfg)
        p.calendars[k]=m
        arrays.update({k+'_'+key:z for key,z in m.items()})
        if hasattr(p,'register'):
            p.register(p,k,b,cfg)
    if hasattr(p,'output'):
        name,=[k for k,s in SCENARIOS.items() if s==cfg]
        np.savez_compressed(p.output/('calendar_'+name+'.npz'),**arrays)
    return b


def detail(p,b,arr,cfg):
    z=summary(p,b,arr,cfg,PAIRS)
    prior={(x['day'],x['j']):x['sell'] for x in b['T'] if x['q']}
    for k in 'ABC':
        changed=np.zeros(2,int)
        for x in b[k]:
            if x['q'] and prior.get((x['day'],x['j']),-1)>x['sell']:
                changed[int(x['day']>=p.split)]+=1
        z[k].update(reduced=changed,fixed=changes(p,b[k],b['U'],cfg))
    return z


def power(k,s):
    t=s['extra'][k]
    return coverage(s,'TUX') and min(t['paired'])>=20 and min(t['reduced'])>=10


def checks(k,s):
    z=s['base']
    t=z['extra'][k]
    a,b=z['arms'][k],z['arms']['T']
    return dict(relative=min(t['comparison'])>0,frequent=min(t['frequent'])>0,
                risk=a['drawdown_pct']<b['drawdown_pct'] and a['annual_pct']>=b['annual_pct'])
