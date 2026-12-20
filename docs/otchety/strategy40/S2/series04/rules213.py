"""Previous-year classification reconstructed from the control's settled trades."""
import numpy as np
from .rules193 import rules as fixed,FILES as PRIOR
from .rules187 import SECTOR,FILES as MORE
from .rules204 import GROUPS,PAIRS,detail as exposure

MATCH=False
FILES=(*PRIOR,*MORE,'rules193.py','rules204.py','rules187.py')


def completed(history,years,year):
    closed=history['day']+history['sell']//54
    return history[(history['q']>0)&(years[closed]==year)]


def choose(p,k,d,j,history):
    year=p.years[d]
    if k=='D' or year==2015:
        return True
    h=completed(history,p.years,2015 if k=='A' else year-1)
    if k=='C':
        return SECTOR[j]>=0 and h['net'][(SECTOR[h['j']]==SECTOR[j])&(h['j']!=j)].sum()>0
    x=h[h['j']==j]
    if k=='A':
        return len(x)>=3
    return sum(t['net']-t['debit']*p.rf[t['day']+1:t['day']+1+t['sell']//54].sum() for t in x)>=0


def rules(p):
    d=fixed(p)['A']
    p.years=p.days.year.values
    p.training=True
    p.adjust=choose
    p.extra_fields=[('effective','f8')]
    return dict.fromkeys('ABCD',d)


def detail(p,b,arr,cfg):
    extra=exposure(p,b,arr,cfg)
    for k in 'ABC':
        x,y=b[k],b['D']
        assert np.array_equal(x['net'][x['q']>0],y['net'][x['q']>0])
        delta=arr[k]['net']-arr['D']['net']
        by_name=delta[p.years>=2017].sum(0)
        extra[k].update(after=(by_name.sum()-by_name.max())/100,
                        excluded=(y['debit']-x['debit']).sum()/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,after=t['after']>0)
