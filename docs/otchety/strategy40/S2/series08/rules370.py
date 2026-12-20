"""One causal history per scenario using only previously liquidated extensions."""
import numpy as np
from k12dev import NAMES
from rules81 import SECTORS
from book import price,charge
from .panel_exit import (FILES,VARIABLE,MATCH,PAIRS,trade,detail as summary,coverage,make,
                         power as enough)

KEYS='UVABCTX'
GROUPS=[(k,) for k in KEYS]
OTHERS={NAMES.index(n):[NAMES.index(m) for m in g.split() if m!=n] for g in SECTORS for n in g.split()}


def register(p,k,b,cfg):
    if k!='V':
        return
    history=[]
    for x,y in zip(b['U'],b['V']):
        assert (x['day'],x['j'],x['buy'])==(y['day'],y['j'],y['buy'])
        q=int(min(x['q'],y['q']))
        if not q or x['sell']<440:
            continue
        def credit(row):
            a,c=charge(q,price(row['x'],-cfg.bp))
            return a-c
        assert x['o']==y['o'] and y['sell']//54==4
        history.append([int(x['day'])+int(x['sell'])//54,int(x['j']),credit(x),credit(y)])
    p.paid=np.array(history,np.int64).reshape(-1,4)


def decision(p,k,d,j,owners,a,cfg):
    if k not in 'ABC':
        return k!='V'
    h=p.paid[p.paid[:,0]<d]
    if k=='A':
        m=h[:,1]==j
    elif k=='B':
        m=(p.months[h[:,0]]//12==p.months[d]//12-1)&np.isin(h[:,1],OTHERS.get(j,[]))
    else:
        m=p.months[h[:,0]]==p.months[d]-1
    a['training']=m.sum()
    a['result']=(h[m,2]-h[m,3]).sum()
    if m.any():
        a['last_paid']=h[m,0].max()
    return a['result']>=0 if k=='C' else a['result']>0


def rules(p):
    p.sequence=KEYS
    out=make(p,decision,KEYS)
    p.months=p.days.values.astype('datetime64[M]').astype(np.int64)
    p.meta.extend([('training','i4'),('result','i8'),('last_paid','i4')])
    p.fixed.add('V')
    p.register=register
    return out


def detail(p,b,arr,cfg):
    z=summary(p,b,arr,cfg)
    z['U']['payments']=p.paid
    for k in 'ABC':
        x=b[k]
        reviewed=(x['q']>0)&(x['nday']==-1)
        gain=(arr[k]['net']-arr['T']['net']).sum(1)
        result=[]
        for m in np.split(np.arange(len(gain)),[p.split]):
            peak=max(gain[m][p.months[m]==t].sum() for t in np.unique(p.months[m]))
            result.append((gain[m].sum()-peak)/100)
        z[k].update(unseen=(reviewed&(x['training']==0)).sum(),reviewed=reviewed.sum(),no_month=result)
    return z


def power(k,s):
    return enough(k,s) and coverage(s,'V')


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(t['comparison'])>0,frequent=min(t['frequent'])>0,
                month=min(t['no_month'])>0)
