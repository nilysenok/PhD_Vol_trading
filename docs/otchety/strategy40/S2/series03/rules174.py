"""Actual funding debit is diagnostic only."""
from dataclasses import replace
import numpy as np
from k12dev import cap,M
from .rules161 import recovery,PAIRS,GROUPS,FILES as HISTORY
from .night import info,scaled,normal
FILES=(*HISTORY,'rules161.py')


def calendar(days,rf):
    gaps=np.diff(days.values.astype('datetime64[D]')).astype(int)
    following=np.r_[gaps,1]
    return following,rf*following/np.r_[1,gaps]


def rules(p):
    u=recovery(p)
    p.hold=u.signal
    g,r=calendar(p.days,p.rf)
    w=np.ones_like(u.shock)
    w[p.first:]=1/g[:,None]
    threshold=np.inf*w
    threshold[p.first:]=1.e7/M*(1.0014+r[:,None])
    liquid=np.minimum(cap(p,46),cap(p,8))*.1>=threshold
    return dict(A=replace(u,weight=.5),B=replace(u,weight=w),
                C=replace(u,accept=u.signal&liquid),D=u)


def funding(p,x):
    cash=x['net']-x['debit']*p.rf[x['day']+1]
    return np.array([cash[m].sum()/100 for m in (x['day']<p.split,x['day']>=p.split)])


def detail2(p,b,arr,cfg):
    extra={}
    for k in 'ABCD':
        x,y=b[k],b['D']
        v=info(p,x)
        net=funding(p,x)
        assert abs(net.sum()+v['interest']-x['net'].sum()/100)<1.e-6
        extra[k]=dict(**v,equal=scaled(x,y,p.split),funded=net,
                      diff=net-funding(p,y),multiple=x['net'].sum()/100/v['interest'] if v['interest'] else None)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(**normal(k,s),funding=min(t['funded'])>0 and min(t['diff'])>0)
