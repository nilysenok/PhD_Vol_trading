"""Rest for two evening bars, optionally cancel or cross afterwards."""
from dataclasses import replace
import numpy as np
from .night import events,starts,books,info,normal
from .rules153 import regimes
FILES=('rules153.py','rules152.py','rules139.py')
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def signal(p):
    z,s,u=events(p)[0]
    ok,m=regimes(p.close[:,:,45])
    return z,s,starts(p,u)&ok&m[0]


def rules(p):
    z,s,e=signal(p)
    r=books(p,z,s,e,[e]*3)
    for k,t in zip('ABC',['limit','cancel','buy']):
        r[k]=replace(r[k],exit='night_'+t,anchor=p.close[:,:,45]*(1-.0014))
    return r


def detail2(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y,a=b[k],b['D'],b['A']
        passive=np.isin(x['route'],['limit1','limit2'])&(x['q']>0)
        h=x[passive]
        better=p.open[h['day']+p.first,h['j'],h['buy']]<h['o']
        change=((x['q']>0)!=(a['q']>0))
        w=np.minimum(x['debit'],y['debit'])
        v=w*(x['net']/x['debit'].clip(min=1)-y['net']/y['debit'].clip(min=1))
        m=[x['day']<p.split,x['day']>=p.split]
        extra[k]=dict(**info(p,x),equal=[v[g].sum()/100 for g in m],pairs=[(w[g]>0).sum() for g in m],
                      changes=[change[g].sum() for g in m],added=[(x['net']-a['net'])[g].sum()/100 for g in m],
                      better=better.sum(),limit=len(h),missed=y['net'][x['q']==0].sum()/100,
                      rescue=x['net'][~passive].sum()/100)
    return extra


def checks(k,s):
    t=normal(k,s)
    if k!='A':
        t['rest']=min(s['base']['extra'][k]['added'])>0
    return t


def power(k,s):
    v=s['extra'][k]
    return min(v['pairs'])>=20 and (k=='A' or min(v['changes'])>=10)
