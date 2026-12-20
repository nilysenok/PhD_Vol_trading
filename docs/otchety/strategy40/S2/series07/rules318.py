"""Final shock with prior information only. Attribute overlaps after execution."""
import numpy as np
from series02.daily import lag
from .late import build,fall,details,accept as checks,coverage,FILES,VARIABLE,MATCH
GROUPS=[tuple('ABCU'),tuple('XD')]
PAIRS=[(k,'U',0.) for k in 'ABC']


def masks(p):
    u=fall(p,49,51)
    last=np.zeros_like(u,int)
    for t in range(7,47,3):
        last[fall(p,t,t+3)]=t
    a=u&(last==0)&p.present[:,:,7:49].all(2)
    b=np.zeros_like(u)
    for i,j in zip(*np.where(u&(last>0))):
        t=last[i,j]
        level=p.open[i,j,t]
        b[i,j]=(p.close[i,j,t+3:49]>=level).any() and p.close[i,j,50]<level
    opposed=p.present[:,:,49:51].all(2)&(p.close[:,:,50]<p.open[:,:,49])
    return dict(A=a,B=b,C=u&(lag(opposed)==1),U=u)


def rules(p):
    return build(p,{51:masks(p)})


def origin(p,x,y):
    prior=y[y['q']>0]
    start=prior['day']*54+prior['buy']
    end=prior['day']*54+prior['sell']
    kind=np.zeros(len(x),int)
    for i in np.flatnonzero(x['q']):
        a=x[i]
        t=int(a['day'])*54
        o,z=t+int(a['buy']),t+int(a['sell'])
        match=(prior['j']==a['j'])&(start<z)&(end>o)
        if match.any():
            kind[i]=1 if (start[match]<=o).any() else 2
    halves=x['day']<p.split,x['day']>=p.split
    masks=[[h&(x['q']>0)&(kind==code) for h in halves] for code in (0,1,2)]
    return dict(groups=[[v.sum() for v in m] for m in masks],
                amounts=[[x['net'][v].sum()/100 for v in m] for m in masks])


def detail(p,b,arr,cfg):
    extra=details(p,b,cfg,PAIRS)
    for k in 'ABC':
        z=extra[k]
        z.update(origin(p,b[k],b['X']))
        assert z['groups'][0]==z['other'] and z['amounts'][0]==z['rest']
        assert np.sum(z['groups'][1:])==z['shared']
    return extra


def power(k,s):
    return coverage(s,'UX') and min(s['extra'][k]['other'])>=20
