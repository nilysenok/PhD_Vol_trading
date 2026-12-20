"""Specify a regular clock before the day's orders and reconcile each first night."""
from decimal import Decimal
import numpy as np
from book import cents
from series04.rules180 import scale,normalized
from .rules268 import (conditions,choose,detail as history,checks as required,power as enough,
                       MATCH,VARIABLE,PAIRS,SLOTS,FILES as OLD)
FILES=(*OLD,'rules268.py')
GROUPS=[tuple('ABCDTUV')]


def calendar(p,starts):
    d,j,t=np.indices(starts.shape)
    n=d-p.first+3*j
    yes=n%42==0
    return yes&(t==1),yes&(t==7+n//42%5),yes&(t==11)


def rules(p):
    z,s,_,cases=conditions(p)
    d=cases[0]
    a=d&(SLOTS==10)&(p.close[:,:,12]<p.close[:,:,0])[:,:,None]
    b=d&(SLOTS>=28)
    c=d&(SLOTS==40)&(p.close[:,:,42]<p.open[:,:,37])[:,:,None]
    p.entries={}
    return {k:choose(p,k,z,s,dates) for k,dates in
            zip('ABCDTUV',(a,b,c,d,*calendar(p,d)))}


def night(p,x):
    gap=np.zeros(2,np.int64)
    money=np.zeros(2,np.int64)
    for r in x[x['q']>0]:
        i,j=int(r['day'])+p.first+1,int(r['j'])
        first=p.open[i,j,p.present[i,j]][0]
        g=(Decimal(str(first))-Decimal(str(r['mark'])))*int(r['q'])
        idx=int(r['day']>=p.split)
        gap[idx]+=cents(g)
        money[idx]+=r['net']
    return dict(first_gap=gap/100,no_first=(money-gap)/100)


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    for k,x in b.items():
        extra[k].update(night(p,x))
    for k,d in zip('ABC','TUV'):
        extra[k].update(ordinary=normalized(scale(p,b[k]),scale(p,b[d])))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(**required(k,s),ordinary=min(t['ordinary'])>0,no_first=min(t['no_first'])>0)


def power(k,s):
    v=s['extra'][dict(A='T',B='U',C='V')[k]]
    return enough(k,s) and min(v['indices'])>=20 and v['missing']<=.05*v['count']
