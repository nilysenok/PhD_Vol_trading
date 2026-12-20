"""One morning allocation, cap and measurement per simultaneous exit."""
from dataclasses import replace
import numpy as np
from k12dev import cap
from book import execute
from series02.legs import fund
from .night import info
from .rules161 import recovery,GROUPS,PAIRS,FILES as HISTORY
FILES=(*HISTORY,'rules161.py','../series02/legs.py')


def rules(p):
    u=recovery(p)
    a=np.zeros_like(u.reference)
    b=np.where(cap(p,1)>=cap(p,8),0,8)
    later=p.low[:,:,1]*p.volume[:,:,1]>=cap(p,1)
    c=np.where(np.roll(later,-1,axis=0),8,10)
    p.due=dict(A=(a,a+8),B=(b,a+8),C=(a,c),D=(a+8,a+8))
    return {k:replace(u,budget='legs',exit='morning',weight=.5,anchor=m)
            for k,m in zip('ABCD',[a,b,c,a+8])}


def trade(p,r,cfg):
    def assemble(money):
        def leg(k):
            return execute(p,replace(r[k],budget='past'),cfg,money-2,True)
        a,b,c,d=map(leg,'ABCD')
        return dict(A=[a,d],B=[b,d],C=[a,c],D=[d,d])
    return fund(p,cfg,assemble)


def detail2(p,b,arr,cfg):
    extra={}
    for k in 'ABCD':
        for f in ('day','j','q','debit','buy','o'):
            assert np.array_equal(b[k][f],b['D'][f])
        late=[]
        for t,leg in zip(p.due[k],p.legs[k]):
            wanted=t[leg['day']+p.first,leg['j']].clip(min=1)
            late.append((leg['sell']>54+wanted).sum())
        h=b[k]
        masks=[h['day']<p.split,h['day']>=p.split]
        extra[k]=dict(**info(p,h),miss=late,
                      changed=[(h['sell'][m]!=b['A']['sell'][m]).sum() for m in masks],
                      added=[(h['net']-b['A']['net'])[m].sum()/100 for m in masks])
    return extra


def checks(k,s):
    a=s['base']['arms']
    t=dict(pressure=a[k]['over_sell']<a['D']['over_sell'],tail=a[k]['worst'][0][1]>=a['D']['worst'][0][1])
    if k=='C':
        t['later']=min(s['base']['extra'][k]['added'])>0
    return t


def power(k,s):
    return k!='C' or min(s['extra'][k]['changed'])>=10
