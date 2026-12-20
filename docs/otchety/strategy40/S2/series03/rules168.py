"""Stateful decisions replayed from the last realized trades in each book."""
from dataclasses import replace
import numpy as np
from book import execute
from series02.legs import fund
from .rules165 import rules as start,FILES as HISTORY,PAIRS,GROUPS
from .night import info,scaled,normal
FILES=(*HISTORY,'rules165.py','../series02/legs.py')


def rules(p):
    u=replace(start(p)['B'],budget='legs')
    return dict.fromkeys('ABCD',u)


def apply(p,key,full,half,omit):
    book=full.copy()
    last={}
    losses={}
    for i,r in enumerate(book):
        j,d=r['j'],r['day']
        if key=='B' and losses.get(j,0)<0:
            book[i]=half[i]
        if j in last:
            old=last.pop(j)
            if key=='A' and not (p.close[p.first+old['day']+1:p.first+d+1,j,45]>=old['o']).any():
                book[i]=omit[i]
                last[j]=old
            if key=='C' and old['sell']>=62:
                book[i]=omit[i]
        losses[j]=min(0,losses.get(j,0)+r['net'])
        if r['net']<0:
            last[j]=r.copy()
    return book


def trade(p,r,cfg):
    t=replace(r['D'],budget='past')
    def assemble(money):
        x,y,z=[execute(p,a,cfg,money,True) for a in
               (t,replace(t,weight=.5),replace(t,accept=np.zeros_like(t.signal)))]
        return dict(D=[x],**{k:[apply(p,k,x,y,z)] for k in 'ABC'})
    return fund(p,cfg,assemble)


def detail2(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['D']
        w=np.minimum(x['debit'],y['debit'])
        v=w*(x['net']/x['debit'].clip(min=1)-y['net']/y['debit'].clip(min=1))
        extra[k]=dict(**info(p,x),equal=scaled(x,y,p.split),common=v.sum()/100,
                      removed=y['net'][x['q']==0].sum()/100,
                      smaller=((x['q']>0)&(x['q']<y['q'])).sum())
    return extra


def checks(k,s):
    a=s['base']['arms']
    return dict(**normal(k,s),risk=a[k]['drawdown_pct']<a['D']['drawdown_pct'])
