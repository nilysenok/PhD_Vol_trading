"""One common entry and a separate frequent calendar for a first recovery."""
import numpy as np
from book import Rule
from series04.rules178 import recovery
from series04.longbook import block
from series07.orders import VARIABLE,submit,coverage
from series07.late import fall
from series07.rules311 import pairs
from .rules347 import omitted
from .rules352 import savings,FILES as OLD

FILES=(*OLD,'rules352.py','../series03/rules161.py','../series04/rules178.py')
GROUPS=[tuple('ABCTU'),('X',)]
PAIRS=[(k,'T',0.) for k in 'ABC']


def sequence(p,src,slot,short,long,decision,keys='ABCTUX'):
    p.market_only,p.submit,p.entries=True,submit,{}
    p.extra_fields=[('posted','i8'),('guard','f8'),('release','i4')]
    if slot==2:
        p.extra_fields.append(('nday','i4'))
    p.decision_slot,p.horizon=slot,long
    selected=block(p,src.signal,long)
    out={}
    for k in keys:
        fast=k=='X'
        e=src.signal if fast else selected
        p.entries[k]=np.where(e,slot,2)
        due=54*(short if fast else long)+8
        out[k]=Rule(src.reference,src.shock,src.scale,e,e&np.isfinite(p.close[:,:,slot-1]),
                    np.full_like(src.shock,np.inf),np.full_like(src.shock,due),slot,52,'multi')
    def prepare(p,k,row,cfg,earlier):
        row['release']=row['day']+(short if k=='X' else long)
        if slot==2:
            row['nday']=row['day']-1
    def execute(p,k,i,j,o,q,cost,cfg,limit):
        if k in 'XT':
            return short*54+8
        return limit if k=='U' else decision(p,k,i,j,cfg)*54+8
    p.prepare,p.execute=prepare,execute
    return out


def decision(p,k,i,j,cfg):
    index=p.market[:,1,3]
    if k=='A':
        z=np.log(p.close[i+1,j,1]/index[i+1])
        return 6 if z<p.average[i,j] else 1
    if k=='C':
        return 6 if p.daily_hit[i,j] else 1
    if not index[i+1]<p.market[i,45,3]:
        return 1
    return next((d for d in range(2,6) if index[i+d]>index[i+d-1]),6)


def rules(p):
    src=recovery(p)
    p.average=np.log(src.reference/p.market[:,45,3,None])-src.shock
    p.daily_hit=np.logical_or.reduce([fall(p,t,t+3) for t in range(7,41,3)])
    return sequence(p,src,46,1,6,decision)


def detail(p,b,arr,cfg):
    extra={'U':pairs(p,b['U'],b['T']),'T':dict(missed=omitted(p,b['T'],b['X']))}
    for k in 'ABC':
        extra[k]=dict(**pairs(p,b[k],b['T']),full=pairs(p,b[k],b['U']),
            savings=-savings(p,b['T'],b[k]),
            frequent=[z.sum()/100 for z in np.split(arr[k]['net']-arr['X']['net'],[p.split])])
    for k in 'ABCTU':
        extra[k]['omitted_at_order']=missed_at_order(p,b[k],b['X'],p.decision_slot,p.horizon)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(cash=min(t['profit']+t['savings'])>0,frequent=min(t['frequent'])>0)


def power(k,s):
    return coverage(s,'TUX') and min(s['extra'][k]['changes'])>=10


def missed_at_order(p,book,x,slot,horizon):
    occupied={}
    early=set()
    for r in book:
        d=int(r['day'])
        early.add((d,r['j']))
        for i in range(d+1,d+horizon+1):
            occupied[i,r['j']]=r
    out={k:np.zeros((2,2),np.int64) for k in ('edge','held','closed','empty')}
    for r in x:
        d,j=int(r['day']),r['j']
        if not r['q'] or (d,j) in early:
            continue
        if d+horizon>=len(p.days):
            k='edge'
        else:
            prior=occupied[d,j]
            h,t=divmod(int(prior['sell']),54)
            sold=(int(prior['day'])+h,t)<(d,slot)
            k='empty' if not prior['q'] else 'closed' if sold else 'held'
        out[k][int(d>=p.split)]+=[1,r['net']]
    return {k:[[n,value/100] for n,value in v] for k,v in out.items()}
