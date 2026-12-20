"""One overnight allocation, two separately tracked sale times."""
from dataclasses import replace
import numpy as np
from k12dev import cap
from book import execute
from .rules107 import starts
from .rules98 import rules as previous
from .auction import PAIRS,GROUPS
from .legs import fund
from rules76 import detail
FILES=('auction.py','rules107.py','rules98.py','legs.py','../rules76.py','../rules65.py')


def rules(p):
    u=previous(p)['A']
    e=starts(u.signal,p.first)
    p.hold=e
    p.liquid=p.low[:,:,6]*p.volume[:,:,6]>=cap(p,6)
    d=replace(u,budget='legs',signal=e,accept=e,weight=.5,exit='hold')
    frac=np.nan_to_num(np.minimum(1,cap(p,8)/cap(p,1)))
    return dict(A=replace(d,weight=.5*frac),B=d,C=d,D=d)


def trade(p,r,cfg):
    def assemble(funds):
        leg=lambda k,exit:execute(p,replace(r[k],budget='past',exit=exit),cfg,funds-2,external=True)
        a,d=leg('A','hold'),leg('D','hold')
        return dict(A=[a,a],B=[leg('B','earlier'),d],C=[d,leg('C','liquid')],D=[d,d])
    return fund(p,cfg,assemble)


def detail2(p,b,arr,cfg):
    all_info={}
    for k in 'ABCD':
        v=b[k]
        legs=p.legs[k]
        m=detail(p,dict(A=v,B=v))['A']
        m['late']=[]
        for i,t in enumerate(legs):
            due=8
            if k=='B' and i==0:
                due=6
            if k=='C' and i==1:
                due=np.where(p.liquid[t['day']+p.first+1,t['j']],8,10)
            m['late'].append((t['sell']>54+due).sum())
        all_info[k]=m
    a,d=b['A'],b['D']
    amount=np.minimum(a['debit'],d['debit'])
    x,y=[v['net']*amount/v['debit'].clip(min=1) for v in (a,d)]
    all_info['balanced']=[(x-y)[mask].sum()/100 for mask in [a['day']<p.split,a['day']>=p.split]]
    return all_info
