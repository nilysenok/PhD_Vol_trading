"""Decide once per morning, before executing any of that morning's sales."""
from dataclasses import replace
import numpy as np
from k12dev import M,cap
from book import FIELDS
from series04.longbook import EXTRA,fill
from series07.rules332 import setup,source,block,evening,coverage,VARIABLE
from series07.rules333 import changes
from .dynamic import FILES as OLD

FILES=(*OLD,'crowd.py','verify_crowd.py','test_crowd.py','../rules81.py','../series04/verify_path.py')
PAIRS=[(k,'U',0.) for k in 'ABC']
GROUPS=[(k,) for k in 'ABCTUX']


def build(p,src,h,n,choice):
    r=setup(p,src,h,n)
    p.raw=src.reference
    p.choice=choice
    p.extra_fields.extend([('review_at','i4'),('owners','i4'),('ready','i4'),('kept','i4')])
    return r


def make(p,choice):
    return build(p,*source(p),block(p,evening(p)[2],5),choice)


def purchase(p,k,a,cfg,i,j,slot,opening,q,lot,debit,fee):
    a['q'],a['o'],a['debit']=q,opening,debit
    assert a['buy']==slot<45 and a['q']==a['posted']


def mask(ids):
    return sum(1<<int(j) for j in ids)


def run(p,k,rule,cfg):
    days,js=np.where(rule.signal[p.first:])
    out=np.zeros(len(days),dtype=FIELDS+EXTRA+p.extra_fields)
    out['day'],out['j']=days,js
    out['nday']=out['review_at']=-1
    out['release']=days+(4 if k=='X' else 8)
    sizes=np.ones_like(rule.reference)
    orders={}
    for a in out:
        orders.setdefault(int(a['day']),[]).append(a)
    wallet=[cfg.reserve]*M
    pending={}
    owners={}
    def submit(a,budget):
        slot=int(p.entries[k][p.first+a['day'],a['j']])
        fill(p,a,replace(rule,entry=slot),cfg,budget,cap(p,slot+cfg.delay,cfg.upper),sizes,k)
    for d in range(len(p.days)):
        for j,a in list(owners.items()):
            if a['sell']>0 and int(a['day'])+int(a['sell'])//54<d:
                wallet[j]+=int(a['net'])
                del owners[j]
        today=pending.pop(d,{})
        if today:
            i=p.first+d
            ready={}
            for j,(a,budget) in today.items():
                if k!='X':
                    hits=np.flatnonzero(p.n[i-4:i,j])
                    if len(hits):
                        a['nday']=d-4+int(hits[0])
                    else:
                        ready[j]=a
            kept=p.choice(p,k,i,ready,set(owners),cfg)
            assert kept<=ready.keys()<=owners.keys()
            flags=mask(owners),mask(ready),mask(kept)
            for j,(a,budget) in today.items():
                a['review_at']=d*54+8
                a['owners'],a['ready'],a['kept']=flags
                initial=tuple(a[field] for field in ('q','buy','debit','posted','guard','o'))
                p.execute=lambda *args:440 if j in kept else 224
                submit(a,budget)
                a['route']='market'
                assert initial==tuple(a[field] for field in ('q','buy','debit','posted','guard','o'))
                assert a['sell']>=a['due']>=224
        for a in sorted(orders.get(d,()),key=lambda x:p.entries[k][p.first+d,x['j']]):
            j=int(a['j'])
            assert j not in owners
            budget=min(wallet[j],cfg.reserve)
            if hasattr(p,'pre_buy'):
                p.pre_buy(p,k,a,cfg,owners)
            p.special_fill=purchase
            submit(a,budget)
            del p.special_fill
            if a['q']:
                pending.setdefault(d+4,{})[j]=(a,budget)
                owners[j]=a
    assert not pending
    return out


def trade(p,rules,cfg,groups):
    p.scenario=cfg
    return {k:run(p,k,r,cfg) for k,r in rules.items()}


def shifted(p,x,y):
    both=(x['q']>0)&(y['q']>0)
    changed=both&(x['sell']!=y['sell'])
    return [(v&changed).sum() for v in (x['day']<p.split,x['day']>=p.split)]


def detail(p,b,arr,cfg):
    z={}
    for k,x in b.items():
        y=x[x['q']>0]
        dur=y['sell']//54
        paid=np.array([a['debit']*p.rf[a['day']+1:a['day']+1+h].sum() for a,h in zip(y,dur)])
        split=np.searchsorted(y['day'],p.split)
        z[k]=dict(adjusted=[v.sum()/100 for v in np.split(y['net']-paid,[split])])
        if k in 'ABC':
            z[k].update(changes(p,x,b['U'],cfg),short=changes(p,x,b['T'],cfg),
                        changes=shifted(p,x,b['U']),extended=shifted(p,x,b['T']),
                        frequent=[v.sum()/100 for v in np.split(arr[k]['net']-arr['X']['net'],[p.split])])
    return z


def power(k,s):
    t=s['extra'][k]
    return coverage(s,'TUX') and min(*t['changes'],*t['extended'])>=10


def checks(k,s):
    a,z=s['base']['arms'],s['base']['extra']
    return dict(cash=all(min(np.subtract(z[k]['adjusted'],z[h]['adjusted']))>0 for h in 'TU'),
                risk=a[k]['exposure_pct']<a['U']['exposure_pct'] and
                     a[k]['drawdown_pct']<a['U']['drawdown_pct'] and a[k]['annual_pct']>=a['U']['annual_pct'],
                frequent=min(z[k]['frequent'])>0)
