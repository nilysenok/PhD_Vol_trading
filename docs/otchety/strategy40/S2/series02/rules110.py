"""Prior-year seasonal risk versus shadow accrual under a frozen registry."""
from dataclasses import replace
from decimal import Decimal
import numpy as np
from k12dev import NAMES
from book import Rule,cents
from .daily import sources
from .rules107 import starts
from rules65 import estimate,read
from rules76 import detail
FILES=('rules107.py','../rules76.py','../rules65.py')
GROUPS=[tuple('ABCD')]
PAIRS=[('A','D',0.),('B','D',0.),('C','B',0.)]


def rules(p):
    z=sources(p)
    e=starts(z['base']&z['own'],p.first)
    p.hold=e
    p.calm=e&(estimate(p.calendar,read())==0)
    d=Rule(z['ref'],z['x'],z['s'],e,e,np.full_like(z['ref'],np.inf),z['ref'],1,43)
    return dict(A=replace(d,entry=3),B=replace(d,exit='hold'),C=replace(d,exit='calm'),D=d)


def detail2(p,b,arr,cfg):
    book=detail(p,dict(A=b['B'],B=b['C']))
    info=dict(B=book['A'],C=book['B'])
    dates=np.unique(b['B']['day'][(b['B']['sell']>=54)&(b['C']['sell']<54)])
    info['cancel']=[sum(dates<p.split),sum(dates>=p.split)]
    events=read()
    for k in 'BC':
        rights=np.zeros_like(arr[k]['net'])
        for r in b[k][b[k]['sell']>=54]:
            d,j=int(r['day']),r['j']
            matched=events.loc[(events.ticker==NAMES[j])&(events.last_cum_date>=p.days[d])
                               &(events.last_cum_date<p.days[d+1])]
            rights[d+1,j]=cents(int(r['q'])*sum(map(lambda v:Decimal(str(v)),matched.dps_rub),Decimal(0)))
        assert round(info[k]['claim']*100)==rights.sum()
        info[k]['grants']=[(v>0).sum() for v in np.split(rights,[p.split])]
        info[k]['timing']=[v.sum()/100 for v in np.split(rights,[p.split])]
    return info
