"""Last year's events versus an early sale; actual entitlements ex post."""
from dataclasses import replace
import numpy as np
from k12dev import NAMES
from rules65 import estimate,read
from series02.daily import lag
from .night import events,starts,order,info
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def month(calendar,records):
    mask=np.zeros((len(calendar),len(NAMES)),bool)
    for row in records.itertuples():
        t=row.record_date
        mask[(calendar.year==t.year+1)&(calendar.month==t.month),NAMES.index(row.ticker)]=True
    return mask


def rules(p):
    z,s,u=events(p)[0]
    e=starts(p,u)
    d=order(p,z,s,e)
    records=read()
    amount=estimate(p.calendar,records)
    p.hold=e
    p.calm=e&~month(p.calendar,records)
    return dict(A=replace(d,accept=e&(amount==0)),B=replace(d,exit='calm'),
                C=replace(d,accept=e&(amount<.02*lag(p.close[:,:,45]))),D=d)


def detail2(p,b,arr,cfg):
    extra={}
    actual=np.zeros_like(p.hold)
    for r in read().itertuples():
        i=p.calendar.searchsorted(r.last_cum_date,side='right')
        if 0<i<len(actual):
            actual[i-1,NAMES.index(r.ticker)]=True
    for k in 'ABCD':
        x,y=b[k],b['D']
        if k=='B':
            for field in ('q','buy','debit','o','j','day'):
                assert np.array_equal(x[field],y[field])
        else:
            yes=x['q']>0
            assert np.array_equal(x[yes],y[yes])
        rights=(x['sell']>=54)&actual[x['day']+p.first,x['j']]
        changed=x['sell']!=y['sell']
        extra[k]=dict(**info(p,x),reduced=changed.sum(),old=y['net'][changed].sum()/100,
                      paid=[(rights&(x['day']<p.split)).sum(),(rights&(x['day']>=p.split)).sum()])
    return extra


def checks(k,s):
    t=s['base']['extra']
    return dict(rights=t[k]['with_claim']>t['D']['with_claim'])
