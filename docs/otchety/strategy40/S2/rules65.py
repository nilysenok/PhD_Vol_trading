"""One-year lagged registry, no use of contemporaneous announcements."""
from dataclasses import replace
import numpy as np
import pandas as pd

from book import Rule, shock
from k12dev import NAMES, RATE, END, sha

EVENT = RATE.parent/'s2_events.csv'
EVENT_SHA = '1863d0e5bc1e81d14966d34eb6c432f8e593dcbf9f140a182e67850d85146b49'
PAIRS = [(key,'D',0.) for key in 'ABC']
GROUPS = [('A','B','C','D')]


def read():
    assert EVENT.resolve()==EVENT and sha(EVENT)==EVENT_SHA
    events = pd.read_csv(EVENT,parse_dates=['record_date','last_cum_date'])
    for k in ('record_date','last_cum_date'):
        assert events[k].notna().all() and events[k].max()<=pd.Timestamp(END)
    eligible=events.loc[events.godna_korr==1]
    assert set(eligible.ticker)<=set(NAMES) and (eligible.dps_rub>0).all()
    return eligible


def estimate(calendar, rows):
    expected=np.zeros((len(calendar),len(NAMES)))
    for r in rows.itertuples():
        age=(calendar-r.record_date).days
        expected[(age>=344)&(age<=386),NAMES.index(r.ticker)]+=r.dps_rub
    return expected


def rules(p):
    p.forecast=estimate(p.calendar,read())
    g=np.vstack([np.full_like(p.close[:1,:,53],np.nan),p.close[:-1,:,53]])
    c,z=p.close[:,:,1],p.close[:,:,2]
    x,s,events=shock(g,c)
    adj=g-p.forecast
    events &= np.isfinite(z) & (adj>0)
    baseline=events & (z<np.sqrt(g*c))
    b=baseline & (np.log(c/np.where(adj>0,adj,np.nan)) < -2*s) & (z<np.sqrt(c*adj.clip(min=0)))
    a=baseline & (p.forecast==0)
    conf=a | (b & (z>c))
    d=Rule(g,x,s,events,baseline,np.full_like(c,np.inf),c,3,9)
    return {k: replace(d,accept=m) for k,m in zip('ABCD',(a,b,conf,baseline))}


def attribution(p, books):
    real=np.zeros_like(p.forecast,dtype=bool)
    for r in read().itertuples():
        i=p.calendar.searchsorted(r.last_cum_date,side='right')
        if 0<i<len(real):
            real[i,NAMES.index(r.ticker)]=True
    realized=real[p.first:]
    flagged=p.forecast[p.first:]>0
    data=dict(flags=flagged.sum(), actual=realized.sum(), overlap=(flagged&realized).sum(),
              predicted_by_stock=dict(zip(NAMES,p.forecast[p.first:].sum(axis=0))))
    for k,b in books.items():
        events=realized[b['day'],b['j']]
        potential=flagged[b['day'],b['j']]
        data[k]={'actual':((b['q']>0)&events).sum(),'net_actual':b['net'][events].sum()/100,
                 'expected':((b['q']>0)&potential).sum(),'net_expected':b['net'][potential].sum()/100}
    return data
