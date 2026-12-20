"""One late shock. The day book contributes an observed position, never money."""
from dataclasses import replace
import numpy as np
from series07.at_open import mixed
from series07.late import strongest,fall,create
from series07.orders import source
from .rules354 import sequence,VARIABLE,PAIRS,checks,power as original,detail as summary,coverage,FILES as OLD

FILES=(*OLD,'rules354.py','../series07/evening.py','../series05/rules224.py','../series07/verify_evening.py')
GROUPS=[('X',),('R',),tuple('ABCTU')]


def find(p,k,d,j):
    if k=='C':
        return next((t for t in range(d+1,d+4) if (t,j) in p.daybook),-1)
    if k not in 'AB':
        return -1
    date,slot=(d,51) if k=='A' else (d+4,8)
    for t in range(date-4,date+1):
        a=p.daybook.get((t,j))
        if a is None:
            continue
        elapsed=(date-t)*54+slot
        if int(a['buy'])<elapsed<=int(a['sell']):
            return t
    return -1


def execute(p,k,i,j,o,q,cost,cfg,limit):
    if k in 'XRT':
        return 224
    if k=='U':
        return 440
    t=find(p,k,i-p.first,j)
    if k=='A':
        return 440 if t<0 else 224
    if k=='B':
        return 440 if t>=0 else 224
    if t<0:
        return 224
    threshold=p.target_x[t+p.first,j]
    if not p.close[i+4,j,1]<threshold:
        return 224
    return next((h*54+8 for h in range(5,8) if p.close[i+h,j,1]>=threshold),440)


def setup(p,day,h,late):
    out=sequence(p,late,51,4,8,None)
    out['R']=out.pop('X')
    p.entries['R']=p.entries.pop('X')
    out['X']=replace(day,accept=day.signal&np.isfinite(
        np.take_along_axis(p.close,(h-1)[:,:,None],2)[:,:,0]))
    p.entries['X']=h
    p.target_x=day.reference
    p.extra_fields.append(('source_day','i4'))
    def prepare(p,k,row,cfg,earlier):
        row['source_day']=-1
        row['release']=row['day']+(4 if k in 'RX' else 8)
    p.prepare,p.execute=prepare,execute
    return out


def rules(p):
    day,h=source(p)
    raw=strongest(p.close[:,:,45])&fall(p,49,51)
    late=create(p,dict(R=raw),51)['R']
    return setup(p,day,h,late)


def trade(p,r,cfg,groups):
    x=mixed(p,dict(X=r['X']),cfg,[groups[0]])
    p.daybook={(a['day'],a['j']):a for a in x['X'] if a['q']}
    b=mixed(p,{k:v for k,v in r.items() if k!='X'},cfg,groups[1:])
    for k in 'ABC':
        for a in b[k]:
            if a['q']:
                a['source_day']=find(p,k,int(a['day']),a['j'])
    return dict(**b,**x)


def intersect(p,rows):
    totals={key:np.zeros((2,2),np.int64) for key in ('active','future','free','sold','other')}
    for r in rows[rows['q']>0]:
        d,j=int(r['day']),r['j']
        a,z=int(r['buy']),int(r['sell'])
        past=next_hit=closed=False
        for t in range(d-4,d+z//54+1):
            v=p.daybook.get((t,j))
            if v is None:
                continue
            start=(t-d)*54+int(v['buy'])
            stop=(t-d)*54+int(v['sell'])
            if start<z and stop>a:
                if start<a:
                    past=True
                else:
                    next_hit=True
            if 0<=stop<51:
                closed=True
        status='active' if past else 'future' if next_hit else 'free'
        for key in (status,'sold' if closed else 'other'):
            totals[key][int(d>=p.split)]+=[1,r['net']]
    return {k:[[n,c/100] for n,c in values] for k,values in totals.items()}


def detail(p,b,arr,cfg):
    extra=summary(p,dict(b,X=b['R']),dict(arr,X=arr['R']),cfg)
    for k in 'ABCTUR':
        extra.setdefault(k,{})['intersection']=intersect(p,b[k])
    return extra


def power(k,s):
    return original(k,s) and coverage(s,'R')
