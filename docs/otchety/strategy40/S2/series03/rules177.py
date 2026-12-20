"""One shared cash history for H, N and Z. Morning signals precede evenings."""
from dataclasses import replace
import numpy as np
from book import execute
from series02.legs import fund
from series02.auction import opening
from series02.daily import lag
from .night import starts,info
from .rules165 import rules as n_signal,FILES as HISTORY
from .rules161 import recovery
FILES=(*HISTORY,'rules165.py','rules161.py','../series02/legs.py','../series02/auction.py')
GROUPS=[tuple('ABCDT')]
PAIRS=[('A','T',0.),('B','D',0.),('C','B',0.)]


def rules(p):
    u=n_signal(p)['B']
    h=recovery(p).signal
    y=opening(p)
    g=y.signal&(p.close[:,:,1]<y.anchor)
    combined=starts(p,h|u.signal)
    p.reuse=True
    v=replace(u,signal=h|u.signal|g,budget='legs',end=10)
    deadline=np.where(h,8,u.anchor)
    reserve=np.where(np.roll(y.signal,-1,axis=0),1,deadline)
    return dict(A=replace(v,accept=combined,anchor=deadline),T=v,
                B=replace(v,accept=combined&~g,anchor=deadline),
                C=replace(v,accept=combined&~g,anchor=reserve),
                D=replace(v,accept=g,anchor=np.zeros_like(deadline)))


def trade(p,r,cfg):
    g=r['D'].accept
    free=g&~(lag(r['B'].accept)==1)
    def assemble(money):
        def night(k):
            return execute(p,replace(r[k],budget='past',end=49),cfg,money,True)
        def morning(a,m):
            t=replace(r['D'],entry=2,exit='target',budget='past',accept=a)
            return execute(p,t,cfg,m,True)
        x=night('C')
        sold=x[x['sell']==55+cfg.delay]
        d,j=sold['day']+1,sold['j']
        after=money.copy()
        after[d,j]+=np.minimum(sold['next_net'],0)
        again=free.copy()
        again[p.first+d,j]=g[p.first+d,j]
        return dict(A=[night('A')],T=[night('T')],B=[night('B'),morning(free,money)],
                    C=[x,morning(again,after)],D=[morning(g,money)])
    return fund(p,cfg,assemble)


def detail2(p,b,arr,cfg):
    n,m=p.legs['B']
    w,c=p.legs['C']
    lost=b['A']['net']-n['net']
    skipped=b['D']['net']-m['net']
    repeat=c['net']-m['net']
    assert np.array_equal(repeat+w['net']-n['net'],b['C']['net']-b['B']['net'])
    out={}
    for k in 'ABC':
        out[k]=dict(**info(p,b[k]),lost=lost.sum()/100,miss=skipped.sum()/100,
                    skipped=((m['q']==0)&(b['D']['q']>0)).sum(),new=m['net'].sum()/100,
                    night=n['net'].sum()/100,again=repeat.sum()/100,
                    early=(w['sell']!=n['sell']).sum(),early_net=(w['net']-n['net']).sum()/100,
                    counts=[((c['q']>m['q'])&t).sum() for t in (m['day']<p.split,m['day']>=p.split)],
                    relative={j:[a.sum()/100 for a in np.split(arr[k]['net']-arr[j]['net'],[p.split])]
                              for j in 'AD'})
    return out


def checks(k,s):
    t=s['base']
    return dict(other=k=='A' or min(map(min,t['extra'][k]['relative'].values()))>0,
                goals=all(t['tests'][k]['goals']))


def power(k,s):
    return k!='C' or min(s['extra'][k]['counts'])>=10
