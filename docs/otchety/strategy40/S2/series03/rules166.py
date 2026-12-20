"""One morning entry per name even when an overnight sale precedes it."""
from dataclasses import replace
import numpy as np
from book import execute
from series02.legs import fund
from series02.auction import opening
from series02.daily import lag
from .night import order,info
from .rules159 import signal,FILES as HISTORY
FILES=(*HISTORY,'rules159.py','../series02/legs.py','../series02/auction.py')
GROUPS=[tuple('ABCD')]
PAIRS=[('A','D',0.),('B','A',0.),('C','B',0.)]


def rules(p):
    z,s,n=signal(p)
    u=opening(p)
    g=u.signal&(p.close[:,:,1]<u.anchor)
    p.reuse=True
    v=replace(order(p,z,s,n|g),exit='morning',budget='legs',anchor=np.zeros_like(z),end=10)
    return {k:replace(v,accept=a) for k,a in zip('ABCD',[n,n&~g,n&~g,g])}


def trade(p,r,cfg):
    g=r['D'].accept
    free=g&~(lag(r['B'].accept)==1)
    def assemble(money):
        def night(k):
            return execute(p,replace(r[k],budget='past',end=49),cfg,money,True)
        def morning(a,m):
            t=replace(r['D'],entry=2,exit='target',budget='past',accept=a)
            return execute(p,t,cfg,m,True)
        x=night('B')
        sold=x[x['sell']==55]
        d,j=sold['day']+1,sold['j']
        after=money.copy()
        after[d,j]+=np.minimum(sold['next_net'],0)
        again=free.copy()
        again[p.first+d,j]=g[p.first+d,j]
        return dict(A=[night('A')],B=[x,morning(free,money)],C=[x,morning(again,after)],D=[morning(g,money)])
    return fund(p,cfg,assemble)


def detail2(p,b,arr,cfg):
    n,m=p.legs['B']
    _,c=p.legs['C']
    lost=b['A']['net']-n['net']
    skipped=b['D']['net']-m['net']
    repeat=c['net']-m['net']
    assert np.array_equal(repeat,b['C']['net']-b['B']['net'])
    out={}
    for k in 'ABC':
        out[k]=dict(**info(p,b[k]),lost=lost.sum()/100,miss=skipped.sum()/100,
                    skipped=((m['q']==0)&(b['D']['q']>0)).sum(),new=m['net'].sum()/100,
                    night=n['net'].sum()/100,again=repeat.sum()/100,
                    counts=[((c['q']>m['q'])&t).sum() for t in (m['day']<p.split,m['day']>=p.split)],
                    relative=[a.sum()/100 for a in np.split(arr[k]['net']-arr['D']['net'],[p.split])])
    return out


def checks(k,s):
    return dict(other=k!='B' or min(s['base']['extra'][k]['relative'])>0)


def power(k,s):
    return k!='C' or min(s['extra'][k]['counts'])>=10
